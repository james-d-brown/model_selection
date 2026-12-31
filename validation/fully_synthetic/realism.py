"""Comparison of fully synthetic constructions with their basins on the attributes that make selection hard
(Appendix G, G.3.3), with standard hydrologic and time-series measures.

Everything is computed on the series alone, by the same steps for the record and for each generated record of the
record's length: no regression, no estimator of the method, no selection. Analysis scale: square root of flow;
departures = minus the seasonal mean from the cyclic penalized spline (anomaly, below).

Source 1, how much each model adds and how alike the models are:
  - same-day correlation of departures: each model with the observations, each pair of models (the correlation
    component of the Kling-Gupta efficiency; Gupta et al. 2009);
  - each model's error sqrt(Q_obs) - sqrt(Q_sim), mean and standard deviation within the deciles of the model's
    simulated sqrt flow (heteroscedasticity with respect to simulated streamflow; Schoups and Vrugt 2010; McInerney
    et al. 2017) and within each calendar month (variance that changes with the season, G.3.3);
  - zero flow: zero share by season, spells per decade, mean spell (days), share of the observations' zero days on
    which a model is also zero (zero_stats), for the series with zero flow in the construction.
Source 2, how long departures last:
  - autocorrelation of the departures of each series and of each model's error (observations minus model), lags 1
    day to a quarter of the record (Box and Jenkins 1976 estimator; Appendix G);
  - periodic autocorrelation (Hipel and McLeod 1994; McLeod 1994): Pearson correlation of departure pairs at lag h
    (1-120 days) whose second day falls in calendar month k, each series and each error; a month is one season;
  - autocorrelation of squared departures of each series (Appendix G).
Source 3, how far a few events dominate:
  - concentration curve of squared departures (share of their sum on the largest days; Appendix G).

The record is placed within the generated records: for each statistic, the share of generated records below the
record and the pointwise 2.5-97.5% range. With R records the range's edges have a coverage error of about
sqrt(0.025 * 0.975 / R): R = 199 gives about +-1.1 percentage points.

  python -m validation.fully_synthetic.realism --bench DIR --records 199 --out OUTDIR \
      --construction "Committed=validation/fully_synthetic/data/constructions" [--construction "Label=FOLDER" ...]

BENCH is the folder of the benchmark simulations (see validation/README.md, Data). Each --construction is a label
and a folder of <gauge>.npz files; each is compared with the record.
"""
from __future__ import annotations

import argparse
import json
import os
import time


import numpy as np
import pandas as pd

from validation.fully_synthetic import construction as CN
from validation.synthetic import season_spline as SS


def anomaly(a, day, wy):
    """a minus its seasonal mean from the cyclic penalized spline, smoothing chosen by leaving out water years
    (persistence_fit_analysis.anomaly with POOLED, on a copy of validation.synthetic.season_spline)."""
    a = np.asarray(a, float)
    n, s = SS._aggregates(a, day, wy, (np.ones_like, lambda v: v))
    ss = SS._aggregates(a, day, wy, (lambda v: v * v,))[0]
    N, S = n.sum(0), s.sum(0)
    scale = np.trace(SS.B.T @ (N[:, None] * SS.B)) / np.trace(SS.P)
    cv = [sum(np.sum(ss[i] - 2 * m * s[i] + n[i] * m * m) for i in range(n.shape[0])
              for m in [SS._fit_mean(N - n[i], S - s[i], lam * scale)]) for lam in SS.LAM]
    mean = SS._fit_mean(N, S, SS.LAM[int(np.argmin(cv))] * scale)
    return a - mean[day]

PERIODIC_LAGS = 120
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]


def acf(x, L):
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    g = np.fft.irfft(f * np.conj(f))[:L + 1]
    return g[1:] / g[0]


def spells(z):
    """(number of spells, mean spell length) of a boolean series: a spell is a run of consecutive True values."""
    starts = np.sum(z[1:] & ~z[:-1]) + int(z[0])
    return starts, (z.sum() / starts if starts else 0.0)


def zero_stats(Q, dates, cols):
    """For each series in cols (fixed per basin): zero share, its share in DJF, MAM, JJA, SON, spells per decade, mean
    spell (days; NaN without zeros) and the share of the observations' zero days on which it is also zero."""
    Z = np.asarray(Q) <= 0
    mon = dates.month.to_numpy()
    dec = len(Z) / 3652.5
    out = []
    for i in cols:
        n_sp, mean_sp = spells(Z[:, i])
        seas = [Z[np.isin(mon, q), i].mean() for q in ([12, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11])]
        both = (Z[:, i] & Z[:, 0]).sum() / Z[:, 0].sum() if (i and Z[:, 0].any()) else np.nan
        out.append([Z[:, i].mean(), *seas, n_sp / dec, mean_sp if n_sp else np.nan, both])
    return np.array(out)


def summarize(Q, dates, names, zero_cols=()):
    """Every statistic of one record (flows Q: days x series, observations first). zero_cols: the series that have
    zero flow in the construction (the same for the record and every generated record)."""
    day = CN.calendar_day(dates)
    wy = dates.year.to_numpy() + (dates.month.to_numpy() >= 10)
    y = np.sqrt(np.clip(np.asarray(Q, float), 0, None))
    m = y.shape[1]
    A = np.column_stack([anomaly(y[:, i], day, wy) for i in range(m)])
    n = len(A)
    L = n // 4
    E = A[:, :1] - A[:, 1:]                                             # error departures, observations minus model
    out = {}
    C = np.corrcoef(A.T)
    out["sameday"] = np.array([C[i, j] for i in range(m) for j in range(i + 1, m)])
    # each model's analysis-scale error, sqrt(Q_obs) - sqrt(Q_sim): mean and standard deviation within the deciles of
    # the model's own simulated sqrt flow (heteroscedasticity with respect to simulated streamflow: Schoups and Vrugt
    # 2010; McInerney et al. 2017) and within each calendar month (variance that changes with the season, G.3.3)
    err = y[:, :1] - y[:, 1:]
    fm, fs, mm, ms = [], [], [], []
    mon = dates.month.to_numpy()
    for j in range(m - 1):
        dec = np.minimum((np.argsort(np.argsort(y[:, j + 1])) * 10) // n, 9)
        fm.append([err[dec == q, j].mean() for q in range(10)])
        fs.append([err[dec == q, j].std() for q in range(10)])
        mm.append([err[mon == k, j].mean() for k in range(1, 13)])
        ms.append([err[mon == k, j].std() for k in range(1, 13)])
    out["err_flow_mean"], out["err_flow_sd"] = np.array(fm), np.array(fs)
    out["err_month_mean"], out["err_month_sd"] = np.array(mm), np.array(ms)
    out["acf_series"] = np.array([acf(A[:, i], L) for i in range(m)])
    out["acf_error"] = np.array([acf(E[:, j], L) for j in range(m - 1)])
    out["acf_sq"] = np.array([acf(A[:, i] ** 2, L) for i in range(m)])
    # periodic autocorrelation (Hipel and McLeod 1994; McLeod 1994): Pearson correlation of the departure pairs
    # (day t - h, day t) whose second day t falls in calendar month k; the days of a month form one season (an
    # assumption: persistence changes little within a month); observations, each model, each model's error
    V = np.column_stack([A, E])
    pa = np.full((V.shape[1], 12, PERIODIC_LAGS), np.nan)
    for k in range(12):
        idx = np.flatnonzero(mon == k + 1)
        for h in range(1, PERIODIC_LAGS + 1):
            tt = idx[idx >= h]
            a, b = V[tt], V[tt - h]
            a, b = a - a.mean(0), b - b.mean(0)
            pa[:, k, h - 1] = (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))
    out["periodic"] = pa                                                # (series then errors, months, lags 1..)
    grid = np.linspace(0, 1, 401)
    conc = []
    for i in range(m):
        s = np.sort(A[:, i] ** 2)[::-1]
        conc.append(np.interp(grid, np.arange(1, n + 1) / n, np.cumsum(s) / s.sum()))
    out["concentration"] = np.array(conc)
    if len(zero_cols):
        out["zeros"] = zero_stats(np.asarray(Q)[:, :m], dates, zero_cols)
    return out


def place(rec, sims):
    """Share of generated records below the record, and the pointwise 2.5, 50 and 97.5% points."""
    S = np.array(sims)
    return dict(share=(S < rec).mean(0), lo=np.quantile(S, 0.025, axis=0), md=np.median(S, 0),
                hi=np.quantile(S, 0.975, axis=0))


def run_basin(bench, g, cons, R, log=print):
    import xarray as xr
    con0 = CN.Construction(g, os.path.join(cons[0][1], f"{g}.npz") if cons[0][1] else None)
    df = xr.open_dataset(os.path.join(bench, f"{g}_benchmark_models.nc")).to_dataframe()
    df.index = pd.to_datetime(df.index)
    df = df[con0.names].dropna()
    # the series with zero flow in the construction (11124500: observations and SAC-SMA); the perennial records'
    # rare model zeros (at most 0.05% of days) are not reproduced by the construction, so not compared
    zero_cols = [i for i, n in enumerate(con0.names) if np.asarray(con0.pzero[n]).max() > 0] if con0.kind != "gaussian" else []
    rec = summarize(df.to_numpy(float), df.index, con0.names, zero_cols)
    years = int(round(len(df) / 365.25))
    res = {}
    for label, folder in cons:
        path = os.path.join(folder, f"{g}.npz") if folder else None
        if path and not os.path.exists(path):
            log(f"{g}: {label}: no construction at {path}, skipped")
            continue
        con = CN.Construction(g, path)
        t0 = time.time()
        sims = []
        for s in range(R):
            d, Q = CN.realization(con, years, 20000 + s)
            sims.append(summarize(np.asarray(Q)[:, :len(con.names)], d, con.names, zero_cols))
        log(f"{g}: {label}: {R} records in {time.time() - t0:.0f} s")
        res[label] = {k: place(rec[k], [s_[k] for s_ in sims]) for k in rec}
    return con0.names, rec, res


def outside(p):
    """Number of entries outside the pointwise 95% range, and the number of entries."""
    sh = np.asarray(p["share"])
    return int(np.sum((sh < 0.025) | (sh > 0.975))), int(sh.size)


def figure(g, names, rec, res, out):
    """Three figures per basin: dependence (source 1 and 2, 3), errors by flow and month, periodic autocorrelation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = len(names)
    short = ["Obs", "SAC", "VIC", "mHm", "HBV", "FUSE"][:m]
    labels = list(res)
    legend = ", ".join(f"{lab} ({['blue', 'orange', 'green'][c]})" for c, lab in enumerate(labels))
    paths = []

    def style(ax, title):
        ax.grid(color=GRID, lw=0.6)
        ax.tick_params(colors=INK2, labelsize=7)
        for s_ in ax.spines.values():
            s_.set_color(GRID)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")

    def band(ax, key, idx, x, xlog=False):
        for c, lab in enumerate(labels):
            p = res[lab][key]
            lo, md, hi = (np.asarray(p[k])[idx] for k in ("lo", "md", "hi"))
            ax.fill_between(x, lo, hi, color=SERIES[c], alpha=0.18, lw=0)
            ax.plot(x, md, color=SERIES[c], lw=1.3)
        ax.plot(x, np.asarray(rec[key])[idx], color=INK, lw=1.5)
        if xlog:
            ax.set_xscale("log")
        ax.axhline(0, color=INK2, lw=0.5)

    # 1. dependence
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(3, 6, hspace=0.55, wspace=0.35)
    ax = fig.add_subplot(gs[0, 0:4])
    pairs = [f"{short[i]}-{short[j]}" for i in range(m) for j in range(i + 1, m)]
    x = np.arange(len(pairs))
    for c, lab in enumerate(labels):
        p = res[lab]["sameday"]
        md, lo, hi = (np.asarray(p[k]) for k in ("md", "lo", "hi"))
        ax.errorbar(x + (c - (len(labels) - 1) / 2) * 0.25, md, yerr=[md - lo, hi - md], fmt="o", ms=3.5,
                    color=SERIES[c], lw=1.2, label=lab)
    ax.plot(x, rec["sameday"], "D", ms=5, color=INK, label="Record")
    ax.set_xticks(x)
    ax.set_xticklabels(pairs, rotation=60, fontsize=6.5)
    ax.legend(fontsize=7, frameon=False)
    style(ax, "1. Same-day correlation of departures")
    ax = fig.add_subplot(gs[0, 4:6])
    band(ax, "concentration", 0, np.linspace(0, 1, 401))
    ax.set_xlim(0, 0.2)
    style(ax, "3. Obs: concentration of squared departures")
    L = len(rec["acf_series"][0])
    lag = np.arange(1, L + 1)
    for i in range(m):
        ax = fig.add_subplot(gs[1, i])
        band(ax, "acf_series", i, lag, xlog=True)
        style(ax, f"2. {short[i]}: autocorrelation")
    for j in range(m - 1):
        ax = fig.add_subplot(gs[2, j])
        band(ax, "acf_error", j, lag, xlog=True)
        style(ax, f"2. Error Obs-{short[j + 1]}: autocorrelation")
    ax = fig.add_subplot(gs[2, m - 1])
    band(ax, "acf_sq", 0, lag, xlog=True)
    style(ax, "2. Obs: squared departures, autocorrelation")
    fig.suptitle(f"{g}: record (black) and generated records (median, 95% range): {legend}", fontsize=10, x=0.01,
                 ha="left")
    paths.append(os.path.join(out, f"attributes_{g}_dependence.png"))
    fig.savefig(paths[-1], dpi=110, bbox_inches="tight")
    plt.close(fig)

    # 2. errors by simulated flow and by month (analysis scale)
    fig, axes = plt.subplots(m - 1, 4, figsize=(16, 3 * (m - 1)), squeeze=False)
    for j in range(m - 1):
        for col, (key, xl, title) in enumerate([("err_flow_mean", "decile of simulated sqrt flow", "error mean"),
                                                ("err_flow_sd", "decile of simulated sqrt flow", "error spread"),
                                                ("err_month_mean", "month", "error mean"),
                                                ("err_month_sd", "month", "error spread")]):
            ax = axes[j, col]
            xx = np.arange(1, 11) if "flow" in key else np.arange(1, 13)
            band(ax, key, j, xx)
            ax.set_xticks(xx)
            if "month" in key:
                ax.set_xticklabels([mo[0] for mo in MONTHS], fontsize=7)
            style(ax, f"1. {short[j + 1]}: {title} (sqrt flow) by {xl}")
    fig.suptitle(f"{g}: errors sqrt(Qobs) - sqrt(Qsim); record (black), {legend}", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    paths.append(os.path.join(out, f"attributes_{g}_errors.png"))
    fig.savefig(paths[-1], dpi=110, bbox_inches="tight")
    plt.close(fig)

    # 3. periodic autocorrelation: observations and each model's error, by month of the second day
    rows = [0] + list(range(m, 2 * m - 1))
    rnames = ["Obs"] + [f"Error Obs-{short[j + 1]}" for j in range(m - 1)]
    fig, axes = plt.subplots(len(rows), 12, figsize=(26, 2.4 * len(rows)), sharey=True, squeeze=False)
    hh = np.arange(1, PERIODIC_LAGS + 1)
    for r, (vi, nm) in enumerate(zip(rows, rnames)):
        for k in range(12):
            ax = axes[r, k]
            for c, lab in enumerate(labels):
                p = res[lab]["periodic"]
                lo, md, hi = (np.asarray(p[q])[vi, k] for q in ("lo", "md", "hi"))
                ax.fill_between(hh, lo, hi, color=SERIES[c], alpha=0.18, lw=0)
                ax.plot(hh, md, color=SERIES[c], lw=1.1)
            ax.plot(hh, np.asarray(rec["periodic"])[vi, k], color=INK, lw=1.3)
            ax.axhline(0, color=INK2, lw=0.5)
            style(ax, f"{nm}, {MONTHS[k]}" if k == 0 else MONTHS[k])
    fig.suptitle(f"{g}: periodic autocorrelation of departures, lag 1-{PERIODIC_LAGS} days, by month of the later day;"
                 f" record (black), {legend}", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    paths.append(os.path.join(out, f"attributes_{g}_periodic.png"))
    fig.savefig(paths[-1], dpi=90, bbox_inches="tight")
    plt.close(fig)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--basins", nargs="+", default=["07060710", "03140000", "01139000", "12447390", "11124500"])
    ap.add_argument("--construction", action="append", required=True, help="LABEL=FOLDER (empty: installed)")
    ap.add_argument("--records", type=int, default=199)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    cons = [c.split("=", 1) for c in a.construction]
    summary = {}
    for g in a.basins:
        names, rec, res = run_basin(a.bench, g, cons, a.records)
        figure(g, names, rec, res, a.out)
        summary[g] = {lab: {k: dict(outside=outside(p)[0], entries=outside(p)[1]) for k, p in r.items()}
                      for lab, r in res.items()}
        if "zeros" in rec:
            summary[g]["zeros_record"] = np.asarray(rec["zeros"]).round(3).tolist()
            for lab, r in res.items():
                summary[g][lab]["zeros_median"] = np.asarray(r["zeros"]["md"]).round(3).tolist()
                summary[g][lab]["zeros_share_below"] = np.asarray(r["zeros"]["share"]).round(2).tolist()
        print(g, json.dumps(summary[g]))
        with open(os.path.join(a.out, "attributes_summary.json"), "w") as f:
            json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()

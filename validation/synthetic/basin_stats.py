"""The statistics that set the synthetic generator for each of the 17 basins (synthetic design, Basin
types), measured on each basin's simulated true flow (truth.Basin) and on its observed flow's error (one
draw of truth.rating_error: obs / true flow). Analysis scale: the square root of flow, a.

Per basin:
- the annual cycle of the mean: least squares of a on [1, harmonics 1..K] of the calendar day, K chosen
  by leave-one-water-year-out prediction error (choose_harmonics; Li, 1987), as the method chooses its
  own seasonal terms;
- the annual cycle of the anomalies' variance: a gamma regression with a log link of the squared
  anomalies on [1, harmonics 1..K] (Davidian and Carroll, 1987), K chosen the same way on the squared
  anomalies, so that the fitted variance is positive;
- the autocorrelation of the standardized anomalies (anomalies divided by the fitted seasonal standard
  deviation), fitted at lags 1 to 3 years by a nested model (Journel and Huijbregts, 1978): the sum of
  independent parts, each the exact autocorrelation of a simple recursion: a fast part (AR(1)), a smooth
  part (AR(2) with a double real root: smooth at short lags, as flow routed through storage), a slow
  part (AR(1)), and a white part; variance shares sum to one. The parts become the generator's
  components;
- the skewness of a and of the standardized anomalies; the zero-flow share;
- the observation error's log standard deviation and lag-1 autocorrelation;
- the standardized anomalies' sample autocorrelation at lags 1 to 3 years, and its standard error at
  long lags under the fitted model (Bartlett's formula), to judge the fit (JSON only);
- the autocorrelation of the squared standardized anomalies at lags 1 to 365 days (JSON only): the
  persistence of large departures, which with the autocorrelation sets the persistence of products of
  anomalies, and so the long-run variance of the tiers' statistics (fourth-order structure);
- the flow signatures of the realism checks (signatures.flow_signatures, prefixed sig_): flow duration
  curve, baseflow index, high-flow frequency, zero-flow spells, recession, persistence and seasonality
  of log flow, timing of annual maxima. These are checks of the generator, not targets.

Usage, from the repository root (one line; writes OUT_basins.csv and OUT_basins.json):
  python -m validation.synthetic.basin_stats --exe EXE --runs sacsma_runs_nldas --daily DAILY --out synthetic_stats --workers 8
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

LAGS = np.arange(1, 3 * 365 + 1)
K_MAX = 20
BASINS = os.path.join(os.path.dirname(__file__), "data", "final_basins.csv")
PARTS = ("fast", "smooth", "slow")
SCALE_BOUNDS = {"fast": (0.3, 10.0), "smooth": (1.0, 120.0), "slow": (10.0, 5000.0)}


def design(days, K):
    from model_selection.preprocessing.seasonal import harmonics
    return np.column_stack([np.ones(len(days)), harmonics(days, 1, K)])


def mean_cycle(a, days, wy):
    """K, coefficients and anomalies of the least-squares annual cycle of a (K by choose_harmonics)."""
    from model_selection.preprocessing.seasonal import choose_harmonics
    K = choose_harmonics(a, days, wy, K_MAX)
    X = design(days, K)
    b = np.linalg.lstsq(X, a, rcond=None)[0]
    return K, b, a - X @ b


def log_variance_cycle(sq, days, wy, iters=100):
    """K (choose_harmonics on sq), coefficients (log scale) and fitted variance of a gamma regression with a
    log link of sq on [1, harmonics 1..K], by iteratively reweighted least squares (constant working
    weights for the gamma family with a log link)."""
    from model_selection.preprocessing.seasonal import choose_harmonics
    K = choose_harmonics(sq, days, wy, K_MAX)
    X = design(days, K)
    b = np.r_[np.log(max(sq.mean(), 1e-12)), np.zeros(X.shape[1] - 1)]
    for _ in range(iters):
        eta = X @ b; mu = np.exp(eta)
        nb = np.linalg.lstsq(X, eta + (sq - mu) / mu, rcond=None)[0]
        done = np.max(np.abs(nb - b)) < 1e-10
        b = nb
        if done:
            break
    return K, b, np.exp(X @ b)


def acf(x, lags):
    x = x - x.mean(); v = np.mean(x * x)
    return np.array([np.mean(x[k:] * x[:-k]) / v for k in lags])


def part_acfs(h, scales):
    """Exact autocorrelations at lags h of the fast (AR(1), e-folding scale), smooth (AR(2) with double
    root exp(-1/scale)) and slow (AR(1)) parts."""
    t_fast, t_smooth, t_slow = scales
    p = np.exp(-1.0 / t_smooth)
    return np.vstack([np.exp(-h / t_fast), p ** h * (1 + h * (1 - p * p) / (1 + p * p)), np.exp(-h / t_slow)])


def fit_nested(r):
    """Variance shares (fast, smooth, slow, white) and scales of the nested model, least squares on r."""
    def unpack(p):
        e = np.exp(p[:4]); return e / e.sum(), np.exp(p[4:])
    def res(p):
        w, t = unpack(p); return w[:3] @ part_acfs(LAGS, t) - r
    lo = np.r_[[-10] * 4, np.log([SCALE_BOUNDS[k][0] for k in PARTS])]
    hi = np.r_[[10] * 4, np.log([SCALE_BOUNDS[k][1] for k in PARTS])]
    best = None
    for t0 in ([2, 10, 100], [1, 20, 400], [3, 5, 60], [1.5, 40, 1000]):
        f = least_squares(res, np.r_[0.0, 0.0, 0.0, -2.0, np.log(t0)], bounds=(lo, hi))
        if best is None or f.cost < best.cost:
            best = f
    w, t = unpack(best.x)
    return w, t, float(np.sqrt(np.mean(res(best.x) ** 2)))


def bartlett_se(w, t, n):
    """Standard error of a sample autocorrelation at long lags under the fitted model (Bartlett, 1946)."""
    h = np.arange(1, 50001)
    rho = w[:3] @ part_acfs(h, t)
    return float(np.sqrt((1 + 2 * np.sum(rho ** 2)) / n))


def basin_stats(exe, runs, daily, gauge, seed=1):
    from model_selection.preprocessing.seasonal import calendar_day, water_year
    from validation.signatures import flow_signatures
    from validation.truth import Basin, rating_error
    t0 = time.time()
    b = Basin(exe, runs, daily, gauge)
    q = b.truth.flow.to_numpy()
    o, _ = rating_error(q, b.dates, b.observed, np.random.default_rng(seed))
    days, wy = calendar_day(b.dates), water_year(b.dates)
    a = np.sqrt(np.clip(q, 0, None))
    k_mean, bm, anom = mean_cycle(a, days, wy)
    k_var, bv, var = log_variance_cycle(anom ** 2, days, wy)
    std = anom / np.sqrt(var)
    r = acf(std, LAGS)
    w, t, rms = fit_nested(r)
    grid = design(np.arange(365), k_mean) @ bm
    ok = np.isfinite(o) & (q > 0) & (o > 0)
    lr = np.log(o[ok] / q[ok]); e = lr - lr.mean()
    return dict(gauge=gauge, days=len(q), observed_days=int(b.observed.sum()), observed_zero_share=b.zero_share,
                loss=b.loss, mean=float(a.mean()), k_mean=k_mean, k_var=k_var,
                seasonal_amp=float((grid.max() - grid.min()) / 2 / a.mean()), seasonal_peak_day=int(np.argmax(grid)),
                sd=float(anom.std() / a.mean()), spread_ratio=float(np.sqrt(var.max() / var.min())),
                skew=float(pd.Series(a).skew()), skew_anom=float(pd.Series(std).skew()),
                zero_share=float(np.mean(q <= 0)),
                **{f"w_{k}": float(x) for k, x in zip(PARTS + ("white",), w)},
                **{f"scale_{k}": float(x) for k, x in zip(PARTS, t)},
                acf_fit_rms=rms, acf_long_lag_se=bartlett_se(w, t, len(std)),
                obs_log_sd=float(lr.std()), obs_log_lag1=float(np.corrcoef(e[1:], e[:-1])[0, 1]),
                mean_coefs=bm.round(6).tolist(), logvar_coefs=bv.round(6).tolist(),
                acf_std=r.round(5).tolist(), acf_sq=acf(std ** 2, LAGS[:365]).round(5).tolist(),
                **{f"sig_{k}": float(v) for k, v in flow_signatures(q, b.dates).items()},
                seconds=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--daily", required=True)
    ap.add_argument("--out", default="synthetic_stats")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    groups = pd.read_csv(BASINS, dtype={"gauge_id": str})
    groups["group"] = groups.group.str.replace("stress: ", "", regex=False)
    rows = []
    import os
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"              # one linear-algebra thread per worker process
    with ProcessPoolExecutor(a.workers, mp_context=__import__("multiprocessing").get_context("spawn")) as ex:
        futs = {ex.submit(basin_stats, a.exe, a.runs, a.daily, g): g for g in groups.gauge_id}
        for f in as_completed(futs):
            r = f.result()
            r["group"] = groups.set_index("gauge_id").group[r["gauge"]]
            rows.append(r)
            print(f"{r['gauge']} {r['group']}: observed zero share {r['observed_zero_share']:.4f}, true flow's "
                  f"{r['zero_share']:.4f}; K mean {r['k_mean']}, K variance {r['k_var']}; correlogram fit rms "
                  f"{r['acf_fit_rms']:.3f} against sampling se {r['acf_long_lag_se']:.3f} ({r['seconds']:.0f} s)", flush=True)
    d = pd.DataFrame(rows).sort_values(["group", "gauge"])
    lists = ["mean_coefs", "logvar_coefs", "acf_std", "acf_sq"]
    d.drop(columns=lists).round(6).to_csv(f"{a.out}_basins.csv", index=False)
    with open(f"{a.out}_basins.json", "w") as fh:
        json.dump(json.loads(d.set_index("gauge").to_json(orient="index", double_precision=6)), fh, indent=1)
    pd.set_option("display.width", 250)
    print(d.drop(columns=lists).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

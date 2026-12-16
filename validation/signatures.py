"""
Hydrologic signatures, computed the same way on observed and simulated series,
which describe the realism of the true flows (validation design, Section 3),
and the readers of the CAMELS files.

Flow (daily, mm/day)
  q_mean; zero-flow frequency and mean length of zero-flow spells; flow
  duration curve at exceedance probabilities 1-95%, divided by mean flow;
  baseflow index (Lyne-Hollick filter, three passes, alpha 0.925; Ladson et
  al., 2013); frequency of high flows (above 9 times the median, days per
  year); recession: median daily ratio Q(t+1)/Q(t) and the exponent b of
  -dQ/dt = a Q^b (Brutsaert and Nieber, 1977) on recession days (a decline of
  at least 5 days, first 2 days dropped); persistence: autocorrelation of the
  deseasonalized log flow at 1 and 30 days, on days with flow; seasonality:
  share of log-flow variance in the mean annual cycle; timing of annual
  maxima: the mean resultant vector of their days of the year (Burn, 1997),
  as its two components, so that timing near the turn of the year is
  continuous.

Climate (daily precipitation, mm/day, and temperature, deg C)
  p_mean; p_seasonality (Woods, 2009, as in CAMELS); frac_snow (share of
  precipitation on days below 0 C); high_prec_freq and high_prec_dur (days at
  least 5 times the mean daily precipitation); low_prec_freq and low_prec_dur
  (days below 1 mm) (Addor et al., 2017).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FDC_P = (1, 5, 25, 50, 75, 95)


def _acf(x, k):
    a, b = x[:-k], x[k:]
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30 or np.nanstd(a[m]) == 0:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


def _runs(mask):
    """Lengths of runs of True."""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def baseflow_index(q, alpha=0.925, passes=3):
    """Lyne-Hollick digital filter, forward-backward passes (Ladson et al., 2013)."""
    b = q.copy()
    for k in range(passes):
        x = b if k % 2 == 0 else b[::-1]
        f = np.zeros_like(x)
        for t in range(1, x.size):
            f[t] = alpha * f[t - 1] + 0.5 * (1 + alpha) * (x[t] - x[t - 1])
        f = np.clip(f, 0, None)
        y = np.clip(x - f, 0, x)
        b = y if k % 2 == 0 else y[::-1]
    return float(b.sum() / q.sum()) if q.sum() > 0 else np.nan


def seasonal_cycle(v, doy, half_width=15):
    """Mean annual cycle of v at each day of year: the mean of the observed
    values within half_width days of it (circular), so that no missing value
    is filled. NaN where no value is observed within the window."""
    ok = np.isfinite(v)
    sums = np.bincount(doy[ok] - 1, weights=v[ok], minlength=365)[:365]
    counts = np.bincount(doy[ok] - 1, minlength=365)[:365].astype(float)
    k = np.ones(2 * half_width + 1)
    wrap = lambda a: np.convolve(np.r_[a[-half_width:], a, a[:half_width]], k, "valid")
    s, c = wrap(sums), wrap(counts)
    cycle = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return cycle[doy - 1]


def flow_signatures(q, dates):
    """Flow signatures of a daily series (NaN for missing)."""
    q = np.asarray(q, float)
    dates = pd.DatetimeIndex(dates)
    ok = np.isfinite(q)
    qv = q[ok]
    mq = qv.mean()
    s = {"q_mean": mq}
    zero = qv <= 1e-6 * max(mq, 1e-12)
    s["zero_freq"] = zero.mean()
    runs = _runs(np.where(ok, q <= 1e-6 * max(mq, 1e-12), False))
    s["zero_spell"] = runs.mean() if runs.size else 0.0
    for p in FDC_P:
        s[f"fdc{p}"] = np.percentile(qv, 100 - p) / mq
    # baseflow index on observed stretches only (no gap is filled)
    run_len = _runs(ok)
    run_start = np.flatnonzero(np.diff(np.r_[0, ok.astype(int)]) == 1)
    num = den = 0.0
    for st, L in zip(run_start, run_len):
        if L >= 30:
            seg = q[st:st + L]
            num += baseflow_index(seg) * seg.sum()
            den += seg.sum()
    s["bfi"] = num / den if den > 0 else np.nan
    s["high_q_freq"] = (qv > 9 * np.median(qv)).sum() / (qv.size / 365.25)
    # recession days
    dq = np.diff(q)
    dec = np.isfinite(dq) & (dq < 0)              # a gap ends a recession
    lens = _runs(dec)
    starts = np.flatnonzero(np.diff(np.r_[0, dec.astype(int)]) == 1)
    idx = np.concatenate([np.arange(st + 2, st + L) for st, L in zip(starts, lens) if L >= 5] or [np.array([], int)])
    q0, q1 = q[idx], q[idx + 1]
    pos = (q0 > 0) & (q1 > 0) & (q0 > q1)
    s["rec_k"] = float(np.median(q1[pos] / q0[pos])) if pos.sum() > 10 else np.nan
    s["rec_b"] = float(np.polyfit(np.log((q0[pos] + q1[pos]) / 2), np.log(q0[pos] - q1[pos]), 1)[0]) if pos.sum() > 20 else np.nan
    # persistence and seasonality of log flow, on days with flow
    lq = np.where(ok & ~(q <= 1e-6 * max(mq, 1e-12)), np.log(np.clip(q, 1e-12, None)), np.nan)
    doy = np.clip(dates.dayofyear.values, 1, 365)
    seas = seasonal_cycle(lq, doy)
    anom = lq - seas
    s["acf1"], s["acf30"] = _acf(anom, 1), _acf(anom, 30)
    v = np.nanvar(lq)
    s["seasonal_share"] = float(np.nanvar(np.where(np.isfinite(lq), seas, np.nan)) / v) if v > 0 else np.nan
    # timing of annual maxima (water years from October)
    wy = dates.year + (dates.month >= 10)
    df = pd.DataFrame({"q": q, "wy": wy, "doy": dates.dayofyear})
    full = df.groupby("wy").q.count()
    df = df[df.wy.isin(full[full > 330].index)]
    th = 2 * np.pi * df.loc[df.groupby("wy").q.idxmax(), "doy"].to_numpy() / 365.25
    s["peak_cos"], s["peak_sin"] = (float(np.cos(th).mean()), float(np.sin(th).mean())) if th.size else (np.nan, np.nan)
    return s


def climate_moments(precip, temp, dates):
    """Climate attributes of daily precipitation and temperature."""
    dates = pd.DatetimeIndex(dates)
    p = np.asarray(precip, float)
    t = np.asarray(temp, float)
    ok = np.isfinite(p) & np.isfinite(t)
    p, t, doy = p[ok], t[ok], dates.dayofyear.values[ok]
    years = p.size / 365.25
    pm = p.mean()
    m = {"p_mean": pm}
    # Woods (2009): sine fits to P and T; seasonality = delta_p sgn(delta_t) cos(2 pi (s_p - s_t) / tau)
    w = 2 * np.pi * doy / 365.25
    X = np.c_[np.ones_like(w), np.sin(w), np.cos(w)]
    bp = np.linalg.lstsq(X, p, rcond=None)[0]
    bt = np.linalg.lstsq(X, t, rcond=None)[0]
    dp, sp = np.hypot(bp[1], bp[2]) / bp[0], np.arctan2(bp[2], bp[1])
    dt_, st = np.hypot(bt[1], bt[2]), np.arctan2(bt[2], bt[1])
    m["p_seasonality"] = float(dp * np.sign(dt_) * np.cos(sp - st))
    m["frac_snow"] = float(p[t < 0].sum() / p.sum())
    high = p >= 5 * pm
    low = p < 1.0
    m["high_prec_freq"] = high.sum() / years
    m["high_prec_dur"] = float(_runs(high).mean()) if high.any() else 0.0
    m["low_prec_freq"] = low.sum() / years
    m["low_prec_dur"] = float(_runs(low).mean()) if low.any() else 0.0
    return m


def hourly_signatures(q, times):
    """Sub-daily signatures of an hourly series (mm/h; NaN for missing):
    Richards-Baker flashiness index (Baker et al., 2004) over consecutive
    observed hours; share of variance within days, of flow and of log flow
    (days with at least 20 observed hours); median and 90th percentile of the
    hourly peak over its day's mean flow, for the largest independent peaks
    (3 per year, at least 72 hours apart, on days with at least 20 observed
    hours)."""
    q = np.asarray(q, float)
    times = pd.DatetimeIndex(times)
    ok = np.isfinite(q)
    pair = ok[1:] & ok[:-1]
    den = q[1:][pair].sum()
    s = {"rb_hourly": float(np.abs(np.diff(q))[pair].sum() / den) if den > 0 else np.nan}
    norm_days = times.normalize()
    day = np.asarray((norm_days - norm_days.min()).days, dtype=np.int64)
    n_obs = np.bincount(day[ok], minlength=day.max() + 1)
    full = n_obs[day] >= 20
    for name, v in (("within_day", q), ("within_day_log", np.log(np.where(q > 0, q, np.nan)))):
        m = np.isfinite(v) & full
        if m.sum() < 100:
            s[name] = np.nan
            continue
        sums = np.bincount(day[m], weights=v[m], minlength=day.max() + 1)
        cnts = np.bincount(day[m], minlength=day.max() + 1)
        dm = (sums / np.maximum(cnts, 1))[day[m]]
        s[name] = float(((v[m] - dm) ** 2).sum() / ((v[m] - v[m].mean()) ** 2).sum())
    x = np.where(ok & full, q, -np.inf)
    sums = np.bincount(day[ok], weights=q[ok], minlength=day.max() + 1)
    daily_mean = sums / np.maximum(n_obs, 1)
    order = np.argsort(x)[::-1]
    n_peaks = int(3 * ok.sum() / 8766)
    blocked = np.zeros(q.size, bool)
    ratios = []
    for i in order:
        if len(ratios) >= n_peaks or not np.isfinite(x[i]):
            break
        if blocked[i]:
            continue
        blocked[max(0, i - 72):i + 73] = True
        if daily_mean[day[i]] > 0:
            ratios.append(q[i] / daily_mean[day[i]])
    s["peak_ratio"] = float(np.median(ratios)) if ratios else np.nan
    s["peak_ratio_q90"] = float(np.quantile(ratios, 0.9)) if ratios else np.nan
    return s


CFS_TO_M3S = 0.0283168


def open_member(source, suffix):
    """A readable file: `source` itself if it is a file ending in suffix, or
    the member of the zip archive `source` whose name ends in suffix."""
    import io
    import zipfile
    if str(source).lower().endswith(".zip"):
        with zipfile.ZipFile(source) as z:
            names = [n for n in z.namelist() if n.endswith(suffix)]
            if len(names) != 1:
                raise FileNotFoundError(f"{len(names)} members of {source} end in {suffix}")
            return io.BytesIO(z.read(names[0]))
    return source


def find(source, suffix):
    """A file in a zip archive (read in place) or under a folder, by name suffix."""
    import glob
    import os
    if str(source).lower().endswith(".zip"):
        return open_member(source, suffix)
    hits = glob.glob(os.path.join(source, "**", f"*{suffix}"), recursive=True)
    if len(hits) != 1:
        raise FileNotFoundError(f"{len(hits)} files under {source} end in {suffix}")
    return hits[0]


def read_camels_flow(source, area_km2):
    """Daily flow in mm/day from a CAMELS usgs_streamflow file (missing, -999,
    as NaN). source is the file, or a file object."""
    d = pd.read_csv(source, sep=r"\s+", header=None, names=["g", "y", "m", "d", "q", "flag"], dtype={"g": str})
    dates = pd.to_datetime(dict(year=d.y, month=d.m, day=d.d))
    q = d.q.where(d.q >= 0).to_numpy(float) * CFS_TO_M3S * 86400 / (area_km2 * 1e6) * 1000
    return q, pd.DatetimeIndex(dates)


def read_camels_forcing(source):
    """Daily precipitation (mm/day) and mean temperature (deg C, the mean of
    tmax and tmin) from a CAMELS basin_mean_forcing file (three header lines:
    latitude, elevation, area; then a table)."""
    d = pd.read_csv(source, sep=r"\s+", skiprows=3)
    cols = {c.lower(): c for c in d.columns}
    year = d[cols.get("year", d.columns[0])]
    month = d[cols.get("mnth", d.columns[1])]
    day = d[cols.get("day", d.columns[2])]
    dates = pd.to_datetime(dict(year=year, month=month, day=day))
    prcp = d[next(c for c in d.columns if c.lower().startswith("prcp"))].to_numpy(float)
    tmax = d[next(c for c in d.columns if c.lower().startswith("tmax"))].to_numpy(float)
    tmin = d[next(c for c in d.columns if c.lower().startswith("tmin"))].to_numpy(float)
    return prcp, (tmax + tmin) / 2, pd.DatetimeIndex(dates)


def read_hourly_flow(source):
    """Hourly flow (mm/h) from a CAMELS hourly streamflow file (Gauch et al.,
    2021), on a regular hourly index. Blank values are missing. Hours whose
    qualifiers include P (provisional, unreviewed USGS data) are treated as
    missing; approved data are kept."""
    d = pd.read_csv(source)
    q = d["QObs(mm/h)"].astype(float)
    if "qualifiers" in d:
        prov = d["qualifiers"].fillna("").str.split("/").apply(lambda xs: any(x.split(" ")[0] == "P" for x in xs))
        q = q.where(~prov)
    s = pd.Series(q.where(q >= 0).to_numpy(), index=pd.to_datetime(d["date"]))
    s = s[~s.index.duplicated()].asfreq("h")
    return s.to_numpy(float), s.index

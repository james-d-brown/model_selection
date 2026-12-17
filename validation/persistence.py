"""Persistent errors for the semi-synthetic series, with the persistence of the streamflow component each
represents (Appendix G, G.5.2, Formulations and realistic sets: "Each persistent error takes the persistence
of the streamflow component it represents").

A component's error cannot be observed, because the true component is never observed, so the error is given
the component's own correlogram, measured on the synthetic truth, at every lag. No model of the correlogram
is fitted.

1. The series is taken on the days it flows. Intermittent flow is the product of whether the stream flows and
   how much flows when it does (Chebaane, Salas and Boes, 1995), and a multiplicative error matters only for
   the amount. A component cannot persist through a period when it is zero, so correlation is counted only
   between days of the same continuous spell of flow, and the error is drawn independently for each spell.
   The model's storages do carry through a dry spell, so the size of one event's flow can depend on the
   last; with few events that dependence cannot be measured, and it is taken to be zero. A perennial series
   is one spell, or a few, and is unaffected.
2. On those days, the series on the analysis scale (the square root of flow) is standardized by its seasonal
   mean and standard deviation, each a Fourier series in the calendar day (Salas et al., 1980; Hipel and
   McLeod, 1994). The number of harmonics minimizes the leave-one-water-year-out prediction error (Li, 1987).
   The variance's cycle is a gamma regression with a log link of the squared anomalies. This code is the
   tests' own: it shares nothing with the method's estimators.
3. The correlogram is the sum of products at each lag over the pairs of days in the same spell, divided by the
   sum of squares: the usual biased estimator (Brockwell and Davis, 1991, section 7.2), pooled over the
   spells as independent records. It is a valid autocovariance (a sum of valid ones), which an estimator
   divided by each lag's number of pairs need not be, and its tail is not dominated by lags with few pairs.
4. In each spell, an error with that correlogram is drawn by circulant embedding (Davies and Harte, 1987; Wood
   and Chan, 1994), which reproduces any valid autocovariance exactly. The lognormal correction and the
   truncation to a spell's length can leave a few small negative eigenvalues: they are set to zero, and their
   share is reported (clipped). On days outside every spell the error is drawn independently (it multiplies a zero
   component, or a formulation the component's spells do not cover). A multiplicative error exp(s g - s^2 / 2) has correlation (exp(s^2 r_g) - 1) / (exp(s^2) - 1)
   where g has correlation r_g, so g is drawn with r_g = log(1 + r (exp(s^2) - 1)) / s^2 and the error has
   the component's correlogram r exactly (the translation approach; Grigoriu, 1995).

of(b) measures a basin's components once and keeps the result on the basin.
"""
from __future__ import annotations

import numpy as np

SERIES = ("fast", "inter", "base", "flow")
K_MAX = 20


# ---------------------------------------------------------------------------------------------------------
# Seasonal standardization (the tests' own code)
# ---------------------------------------------------------------------------------------------------------
def _design(days, K):
    w = 2.0 * np.pi * np.asarray(days, float) / 365.0
    cols = [np.ones(len(w))]
    for k in range(1, K + 1):
        cols += [np.sin(k * w), np.cos(k * w)]
    return np.column_stack(cols)


def _choose_K(y, days, years, k_max=K_MAX):
    """Number of harmonics minimizing the leave-one-water-year-out squared prediction error (Li, 1987)."""
    best, best_err = 0, np.inf
    X_all = _design(days, k_max)
    for K in range(0, k_max + 1):
        X = X_all[:, : 2 * K + 1]
        err = 0.0
        for yr in np.unique(years):
            out = years == yr
            if out.all():
                continue
            b = np.linalg.lstsq(X[~out], y[~out], rcond=None)[0]
            err += float(np.sum((y[out] - X[out] @ b) ** 2))
        if err < best_err:
            best, best_err = K, err
    return best


def standardize(x, dates):
    """Standardized anomalies of the flow x on the days it flows (NaN on the others): square root, seasonal
    mean removed, divided by the square root of the seasonal variance (module docstring, step 2)."""
    x = np.asarray(x, float)
    on = np.isfinite(x) & (x > 0)
    out = np.full(x.size, np.nan)
    if on.sum() < 2 * 365:
        return out
    dates = np.asarray(dates)
    import pandas as pd
    idx = pd.DatetimeIndex(dates)
    days = np.minimum(idx.dayofyear.to_numpy(), 365) - 1
    years = idx.year.to_numpy() + (idx.month.to_numpy() >= 10)
    y, d, yr = np.sqrt(x[on]), days[on], years[on]
    X = _design(d, _choose_K(y, d, yr))
    anom = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    sq = anom ** 2
    V = _design(d, _choose_K(sq, d, yr))
    c = np.r_[np.log(max(sq.mean(), 1e-300)), np.zeros(V.shape[1] - 1)]
    for _ in range(100):                        # gamma regression, log link (iteratively reweighted)
        eta = V @ c
        mu = np.exp(eta)
        nc = np.linalg.lstsq(V, eta + (sq - mu) / mu, rcond=None)[0]
        done = np.max(np.abs(nc - c)) < 1e-10
        c = nc
        if done:
            break
    out[on] = anom / np.sqrt(np.exp(V @ c))
    return out


def spells(x):
    """The id of each day's continuous spell of flow (x > 0), -1 on days without flow."""
    on = np.asarray(x, float) > 0
    start = on & ~np.r_[False, on[:-1]]
    return np.where(on, np.cumsum(start) - 1, -1)


def _segments(spell):
    ids = spell[spell >= 0]
    if ids.size == 0:
        return []
    starts = np.flatnonzero(np.r_[True, np.diff(spell) != 0] & (spell >= 0))
    return [(i, i + int(np.sum(spell == spell[i]))) for i in starts]


def correlogram(z, spell):
    """Correlation at lags 0..(longest spell - 1) over the pairs of days in the same spell (step 3)."""
    z = np.asarray(z, float)
    segs = [(a, b) for a, b in _segments(spell) if np.all(np.isfinite(z[a:b]))]
    if not segs:
        return np.array([1.0])
    L = max(b - a for a, b in segs)
    num = np.zeros(L)
    mu = float(np.mean(np.concatenate([z[a:b] for a, b in segs])))
    for a, b in segs:
        e = z[a:b] - mu
        n = e.size
        size = 1 << int(np.ceil(np.log2(2 * n)))
        f = np.fft.rfft(e, size)
        num[:n] += np.fft.irfft(f * np.conj(f), size)[:n]
    return num / num[0]


# ---------------------------------------------------------------------------------------------------------
# Drawing a series with a given correlogram
# ---------------------------------------------------------------------------------------------------------
class Embedding:
    """The circulant embedding of a correlogram r[0..n-1] (step 4): draws unit-variance Gaussian series of
    length n with that correlation. clipped: the share of the embedding's eigenvalues' total absolute value
    that was negative and set to zero."""

    def __init__(self, r):
        r = np.asarray(r, float)
        n = r.size
        c = np.r_[r, r[-2:0:-1]]
        lam = np.fft.fft(c).real
        neg = lam < 0
        self.clipped = float(-lam[neg].sum() / np.abs(lam).sum())
        lam = np.where(neg, 0.0, lam)
        self.scale = np.sqrt(lam / c.size / (lam.sum() / c.size))   # renormalized to unit variance
        self.n, self.m = n, c.size

    def draw(self, rng):
        w = self.scale * (rng.standard_normal(self.m) + 1j * rng.standard_normal(self.m))
        return np.fft.fft(w).real[: self.n]


def lognormal_correlogram(r, sd):
    """The Gaussian correlogram r_g whose error exp(sd g - sd^2 / 2) has correlogram r (step 4)."""
    if sd <= 0:
        return np.asarray(r, float)
    k = np.expm1(sd * sd)
    return np.log1p(np.asarray(r, float) * k) / (sd * sd)


class BasinPersistence:
    """A basin's component correlograms (SERIES) and their embeddings, by series and error size."""

    def __init__(self, b):
        self.n = len(b.dates)
        self.r, self.spell, self.segments = {}, {}, {}
        for s in SERIES:
            x = b.truth[s].to_numpy()
            self.spell[s] = spells(x)
            self.segments[s] = _segments(self.spell[s])
            self.r[s] = correlogram(standardize(x, b.dates), self.spell[s]) if np.any(x > 0) else None
        self._emb = {}

    def embedding(self, series, sd=0.0, length=None):
        """The embedding of the series' correlogram (lognormal-corrected for sd), for spells of up to
        `length` days (the longest spell when None)."""
        r = self.r[series]
        if r is None:
            raise ValueError(f"{series} never flows: no correlogram")
        L = r.size if length is None else int(min(max(length, 2), r.size))
        key = (series, round(float(sd), 12), L)
        if key not in self._emb:
            self._emb[key] = Embedding(lognormal_correlogram(r[:L], sd))
        return self._emb[key]

    @property
    def clipped(self):
        """The largest share clipped by any embedding built so far, by series."""
        out = {}
        for (s, _, _), e in self._emb.items():
            out[s] = max(out.get(s, 0.0), e.clipped)
        return out

    def gaussian(self, rng, series, sd=0.0):
        """A unit-variance Gaussian series: within each of the series' spells, the series' correlogram
        (lognormal-corrected for sd), independent between spells; independent on days outside them."""
        g = rng.standard_normal(self.n)
        for a, b in self.segments[series]:
            L = b - a
            if L < 2:
                continue
            g[a:b] = self.embedding(series, sd, 1 << int(np.ceil(np.log2(L)))).draw(rng)[:L]
        return g

    def lognormal(self, rng, series, sd):
        """A multiplicative error of mean one, log standard deviation sd, persisting as the series does."""
        if sd <= 0:
            return np.ones(self.n)
        return np.exp(sd * self.gaussian(rng, series, sd) - sd * sd / 2)


def of(b) -> BasinPersistence:
    """The basin's persistence, measured once and kept on the basin."""
    p = getattr(b, "_persistence", None)
    if p is None:
        p = BasinPersistence(b)
        b._persistence = p
    return p


# ---------------------------------------------------------------------------------------------------------
# Check: which construction gives an error that persists as its component does
# ---------------------------------------------------------------------------------------------------------
CHECK_LAGS = (1, 7, 30, 90, 365)
GAP_LAGS = 3 * 365


def check(b, draws=100, seed=0):
    """For each series, the component's correlogram (the target) and the mean correlogram of `draws` errors
    from each construction, measured the same way (within the component's spells, step 3): 'analogue', the AR(1) of the waves before this change (each specialist's e-folding time from
    its analogue rerun's error, model_errors.csv; total flow's own for the shared factor and the nulls);
    'own_efold', the AR(1) with the component's own e-folding time (truth.Basin.efold; surface runoff took
    total flow's); 'correlogram', this module's embedding. Returns rows of the gaps to the target."""
    from validation import truth as T
    from validation.c11.structures import SHARED_SD, SPECIALIST_SD, measured_errors
    per = of(b)
    try:
        m = measured_errors(b.gauge)
        sd = {**m["sd"], "flow": m["shared_sd"]}
        import os
        import pandas as pd
        d = pd.read_csv(os.path.join(os.path.dirname(T.__file__), "c11", "data", "model_errors.csv"),
                        dtype={"gauge": str}).set_index("gauge").loc[b.gauge]
        analogue = {"fast": d.F1_efold_days, "inter": d.PT_efold_days, "base": d.F2T_efold_days}
    except (FileNotFoundError, KeyError):
        sd = {**SPECIALIST_SD, "flow": SHARED_SD}
        analogue = {}
    analogue["flow"] = b.efold["flow"]
    own = {"fast": b.efold["flow"], "inter": b.efold["inter"], "base": b.efold["base"], "flow": b.efold["flow"]}
    rng = np.random.default_rng(seed)
    rows = []
    for s in SERIES:
        if per.r[s] is None:
            continue
        x = b.truth[s].to_numpy()
        on = x > 0
        sp = per.spell[s]
        target = per.r[s]
        G = min(GAP_LAGS + 1, target.size)
        makers = {"correlogram": lambda: per.lognormal(rng, s, sd[s]),
                  "own_efold": lambda: np.exp(sd[s] * T.ar1(rng, per.n, own[s]) - sd[s] ** 2 / 2)}
        if s in analogue:
            makers["analogue"] = lambda: np.exp(sd[s] * T.ar1(rng, per.n, analogue[s]) - sd[s] ** 2 / 2)
        for name, make in makers.items():
            r = np.mean([correlogram(make(), sp)[:G] for _ in range(draws)], axis=0)
            row = {"gauge": b.gauge, "series": s, "construction": name, "flowing_share": float(on.mean()),
                   "max_gap": float(np.max(np.abs(r[1:] - target[1:G]))) if G > 1 else 0.0,
                   "sum_3y": float(r[1:].sum()), "target_sum_3y": float(target[1:G].sum()),
                   "longest_spell": int(target.size),
                   "clipped": per.clipped.get(s) if name == "correlogram" else None,
                   "error": None, "trace": None}
            row.update({f"r{k}": float(r[k]) if k < G else None for k in CHECK_LAGS})
            row.update({f"target_r{k}": float(target[k]) if k < G else None for k in CHECK_LAGS})
            rows.append(row)
    return rows


CHECK_COLUMNS = (["gauge", "series", "construction", "flowing_share", "longest_spell", "max_gap", "sum_3y",
                  "target_sum_3y", "clipped"]
                 + [f"r{k}" for k in CHECK_LAGS] + [f"target_r{k}" for k in CHECK_LAGS] + ["error", "trace"])


def check_task(t):
    """Batch task (model_selection.batch), t = (gauge, opts): the check for one basin, one row per series and
    construction."""
    from validation.truth import Basin
    gauge, opts = t
    b = Basin(opts["exe"], opts["runs"], opts["daily"], gauge)
    return check(b, opts.get("draws", 100))

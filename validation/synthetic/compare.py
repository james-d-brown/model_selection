"""Comparison of the fully synthetic series with each testbed basin (Appendix G, Fully synthetic series,
Comparison with the testbed basins), on the series directly and never through the selection method.

The question is whether the fitted generator could have produced the basin's record: a Monte Carlo test
(Barnard, 1963; Davison and Hinkley, 1997, section 4.2) over records of the basin's length, each summarized by
the same steps as the basin (the number of harmonics is chosen anew for every record). The attributes the
construction sets exactly (the seasonal cycles of the mean and the spread, the skewness and zero flow in a
perennial basin) are reproduced by construction and are not tested. The correlograms are fitted approximately
by a few structures, so they are tested, as whole curves: the global envelope test by extreme rank lengths
(Myllymaki et al., 2017; Mrkvicka et al., 2018; package GET, Myllymaki and Mrkvicka, 2024), which holds its
level over all lags at once. the curve tested
is the correlogram of the truth's standardized anomalies (lags 1 to 3 years). The formulations' errors are not
compared: the fully synthetic errors carry the components' dependence structure (G.5.3, Construction),
because a component's error cannot be observed and its persistence is taken to be the
component's own. Diagnostics, with the same envelopes but no test: the correlogram of the squared standardized
anomalies (lags 1 to 365), and the events curve, the share of the sum of squared standardized anomalies left
after the j largest blocks are removed, blocks one decorrelation lag of the basin's standardized anomalies long
(Politis and White, 2004, as the method estimates it).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from validation.synthetic.basin_stats import LAGS, acf, log_variance_cycle, mean_cycle

ALPHA = 0.01


# ------------------------------------------------------------------------------------------------------------
# Global envelopes by extreme rank lengths
# ------------------------------------------------------------------------------------------------------------
def _pointwise_ranks(T: np.ndarray, side: str = "two") -> np.ndarray:
    """Pointwise ranks of the curves (rows) among each other, 1 the most extreme. 'two': min of the ranks
    from below and from above; 'low': from below only (small values extreme)."""
    from scipy.stats import rankdata
    n = T.shape[0]
    low = rankdata(T, axis=0, method="average")       # tied values share their mean rank, so a point where
    if side == "low":                                  # every curve agrees makes no curve extreme
        return low
    return np.minimum(low, n + 1 - low)


def erl_pvalues(T: np.ndarray, side: str = "two") -> np.ndarray:
    """Each curve's extreme-rank-length p-value among the curves: the share of curves whose sorted pointwise
    ranks are lexicographically at most its own (Myllymaki et al., 2017; Mrkvicka et al., 2018)."""
    R = np.sort(_pointwise_ranks(np.asarray(T, float), side), axis=1)
    n = R.shape[0]
    order = np.lexsort(R.T[::-1])                     # ascending lexicographic: most extreme first
    S = R[order]
    same = np.r_[np.all(S[1:] == S[:-1], axis=1), False]
    last = np.empty(n, int)                           # index of the last curve tied with each position
    end = n - 1
    for i in range(n - 1, -1, -1):
        if not same[i]:
            end = i
        last[i] = end
    p = np.empty(n)
    p[order] = (last + 1) / n
    return p


def envelope(T: np.ndarray, p: np.ndarray, alpha: float = ALPHA):
    """The global 100(1 - alpha)% envelope: pointwise range of the curves whose p-value exceeds alpha."""
    keep = p > alpha
    return T[keep].min(axis=0), T[keep].max(axis=0)


# ------------------------------------------------------------------------------------------------------------
# Summaries, the same steps for the basin and every generated record
# ------------------------------------------------------------------------------------------------------------
def standardized(a, days, wy):
    """Standardized anomalies of the analysis-scale flow a (basin_stats: harmonics chosen on this record)."""
    _, _, anom = mean_cycle(a, days, wy)
    _, _, var = log_variance_cycle(anom ** 2, days, wy)
    return anom / np.sqrt(var)


def events_curve(z, block):
    """Share of the sum of z^2 left after removing the j largest blocks (j = 1..number of blocks - 1)."""
    nb = z.size // block
    s = np.sort((z[: nb * block] ** 2).reshape(nb, block).sum(axis=1))[::-1]
    return 1.0 - np.cumsum(s)[:-1] / s.sum()          # j = 1.. (j = 0 is 1 for every record)


def flow_curves(a, days, wy, block):
    z = standardized(a, days, wy)
    return acf(z, LAGS), acf(z ** 2, LAGS[:365]), events_curve(z, block)


# ------------------------------------------------------------------------------------------------------------
# One basin
# ------------------------------------------------------------------------------------------------------------
def compare_basin(exe, runs, daily, gauge, records, seed=2026):
    from model_selection.preprocessing.seasonal import calendar_day, water_year
    from model_selection.statistics.significance.block_length import estimate_dependence
    from validation.synthetic.generator import basin_loss, generate, load_types
    from validation.truth import Basin
    t0 = time.time()
    bt = load_types()[gauge]
    b = Basin(exe, runs, daily, gauge)
    q = b.truth.flow.to_numpy()
    days, wy = calendar_day(b.dates), water_year(b.dates)
    a = np.sqrt(np.clip(q, 0, None))
    z = standardized(a, days, wy)
    block = int(estimate_dependence(z).decorrelation_lag)
    basin = flow_curves(a, days, wy, block)
    rng = np.random.default_rng(seed)
    dates = b.dates
    if bt.days != q.size:
        raise ValueError(f"{gauge}: the generator's record ({bt.days} days) differs from the truth's ({q.size})")
    L = basin_loss(bt)
    gen = {"acf": [], "acf_sq": [], "events": []}
    for i in range(records):
        g = generate(bt, dates, rng, L).a.to_numpy()
        c = flow_curves(g, days, wy, block)
        for k, v in zip(gen, c):
            gen[k].append(v)
    out = {"gauge": gauge, "group": bt.group, "records": records, "block": block}
    curves = {"acf": (basin[0], np.array(gen["acf"])), "acf_sq": (basin[1], np.array(gen["acf_sq"])),
              "events": (basin[2], np.array(gen["events"]))}
    arrays = {}
    for k, (x, G) in curves.items():
        T = np.vstack([x, G])
        p = erl_pvalues(T)
        lo, hi = envelope(T[1:], p[1:])
        out[f"p_{k}"] = float(p[0])
        arrays[f"{k}_basin"], arrays[f"{k}_lo"], arrays[f"{k}_hi"] = x, lo, hi
        arrays[f"{k}_median"] = np.median(G, axis=0)
    out["passes"] = bool(out["p_acf"] > ALPHA)
    out["seconds"] = time.time() - t0
    return out, arrays


def task(t):
    """Batch task (model_selection.batch), t = (gauge, opts): one basin; writes its JSON and the curves (npz)."""
    gauge, opts = t
    out, arrays = compare_basin(opts["exe"], opts["runs"], opts["daily"], gauge, opts["records"])
    os.makedirs(opts["out"], exist_ok=True)
    with open(os.path.join(opts["out"], f"{gauge}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    np.savez_compressed(os.path.join(opts["out"], f"{gauge}_curves.npz"), **arrays)
    row = {k: v for k, v in out.items() if k.startswith("p_") or k in ("gauge", "passes", "block")}
    row.update(minutes=out["seconds"] / 60, error=None, trace=None)
    return row

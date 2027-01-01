"""The ensemble's free-form version (C11, the free-form tier's exact test).

Derived from the draft's conditions (docs_update/methods_C11_redraft.md: G.5, The free-form tier's exact test; Simplified
series, "A set that takes few values"; G.6 C11, fully synthetic test of the free-form tier):
  (1) each member takes only a few distinct values, spaced to ensure that every sample's nearest neighbour has the
      same values;
  (2) every other formulation depends on the members only through those values, times noise independent of
      everything;
  (3) no formulation depends on the season;
  (4) the samples are independent (as NS7).
Once the selected set carries all the information (all five members), every neighbourhood shares one distribution of
each remaining formulation, and the free-form tier's local permutation is exact.

Construction, from the basin's frozen ensemble:
  latent   independent draws, one per day, of the observations' and the members' scores from N(0, C), C the
           ensemble's correlation averaged over the calendar days (an average of correlation matrices is one), so
           the members keep their shared errors and their information about the observations, without the season.
  members  each member's level is whether its score is above zero (its median): two values, the most a member can
           take while its two levels stay far apart once the tier standardizes it (a standardized gap of 2, larger
           than any other number of equally likely levels gives). The two values are the member's year-distribution
           flows at 0.25 and 0.75 (each half's median).
  obs      the observations' score through their year distribution (pooled over the calendar days, zeros included):
           the observations depend on the members' scores, not only on their levels, which (1)-(4) allow.
  R1, R2   as the semi-synthetic nulls (G.5.2, G.5.3): the member's flow (R1: the member most correlated with the
           observations, the ensemble's rule), or the mean of the five members' flows (R2), times gamma noise of
           mean one and shape 1.5 + 6.5 / (1 + y / y~), y the flow it multiplies and y~ that series' median. Each is a
           function of the members' values times independent noise, so (2) holds.
  N0       an independent draw of the observations' flow.

Whether (1) holds is checked in every realization, not assumed (verify): at each scored round, with the tier's own
neighbour search on the round's conditioning set (the seasonal phase and the selected formulations, standardized),
the share of samples whose permutation partner differs in what the candidate depends on (R1: its member's level;
R2: all five levels; N0: nothing). A record no longer than the tier's sample cap (SelectionConfig.cmi_max_n), with
independent samples, is used whole, so the check sees the tier's own samples.
"""
from __future__ import annotations



import numpy as np
import pandas as pd
from scipy import stats

N_DAYS = 365
SPLIT = 0.1
"""The share of samples at each member's high level. Two levels a standardized distance 1 / sqrt(p (1 - p)) apart
(3.33 at p = 0.1) exceed the largest distance in the standardized seasonal phase (2 sqrt 2 in the tier's max norm),
so a sample's nearest neighbour shares its levels whenever another sample (outside the Theiler window) does. A sample
whose levels no other sample has is left out of the record (realization)."""


def year_quantile(con, n, probs):
    """Series n's year distribution (pooled over the calendar days, zeros included) at the given probabilities, on
    the flow scale."""
    top = max(con.daymap(n, d).value(np.array([0.99999]))[0] for d in range(N_DAYS))
    ys = np.linspace(0.0, top, 6001)
    F = np.zeros(ys.size)
    p0 = con.pzero[n]
    from validation.fully_synthetic.answers import DAY_WEIGHT                  # the days as a record holds them (29 February with 28 February)
    for d in range(N_DAYS):
        F += DAY_WEIGHT[d] * (p0[d] + (1 - p0[d]) * con.daymap(n, d).prob(ys))
    F /= DAY_WEIGHT.sum()
    F = np.maximum.accumulate(F)
    y = np.interp(probs, F, ys, left=0.0)
    return y ** 2


def gamma_noise(y, rng):
    """G.5.3's noise for a series y: mean one, shape 1.5 + 6.5 / (1 + y / median(y))."""
    med = np.median(y[y > 0]) if (y > 0).any() else 1.0
    k = 1.5 + 6.5 / (1 + y / med)
    return rng.gamma(k, 1.0 / k)


def realization(con, years, seed, split=SPLIT):
    """(dates, flows of con.series, levels (n, members)): independent daily samples of the free-form version."""
    dates = pd.date_range("1980-10-01", f"{1980 + years}-09-30", freq="D")
    n = len(dates)
    rng = np.random.default_rng(seed)
    C = con.fit.corr().mean(axis=0)
    S = rng.standard_normal((n, C.shape[0])) @ np.linalg.cholesky(C).T
    members = con.names[1:]
    levels = (S[:, 1:] > stats.norm.ppf(1 - split)).astype(int)
    vals = {m: year_quantile(con, m, np.array([0.5 * (1 - split), 1 - 0.5 * split])) for m in members}
    flows = {m: vals[m][levels[:, j]] for j, m in enumerate(members)}
    grid = np.linspace(0, 1, 20001)
    qo = year_quantile(con, "QObs", grid)
    flows["QObs"] = np.interp(stats.norm.cdf(S[:, 0]), grid, qo)
    y1 = flows[con.nulls["r1_member"]]
    flows["R1"] = y1 * gamma_noise(y1, rng)
    y2 = np.mean([flows[m] for m in members], axis=0)
    flows["R2"] = y2 * gamma_noise(y2, rng)
    flows["N0"] = np.interp(rng.uniform(size=n), grid, qo)
    Q = np.column_stack([flows[s] for s in con.series])
    # A sample whose levels no other sample shares would take its permutation partner from another cell: such
    # samples are left out (every series missing that day). This depends on the levels alone, so each remaining
    # formulation's independence of the observations given the levels is unchanged.
    key = levels @ (2 ** np.arange(levels.shape[1]))
    alone = np.bincount(key, minlength=2 ** levels.shape[1])[key] < 2
    Q[alone] = np.nan
    return dates, Q, levels


def relevant(con, cand, levels, parents=None):
    """What candidate `cand` depends on among the members' values: a key per sample. parents: RF's final selection
    (nulls.py; R1 counts as its member, NU as nothing)."""
    if cand in ("N0", "NU"):
        return np.zeros(levels.shape[0], int)
    if cand == "RF":
        ms = sorted({con.nulls["r1_member"] if p == "R1" else p for p in (parents or [])} & set(con.names[1:]))
        idx = [con.names[1:].index(m) for m in ms]
        return levels[:, idx] @ (2 ** np.arange(len(idx))) if idx else np.zeros(levels.shape[0], int)
    if cand == "R1":
        return levels[:, con.names[1:].index(con.nulls["r1_member"])]
    if cand == "R2":
        return levels @ (2 ** np.arange(levels.shape[1]))
    return None


def violations(con, dates, Q, levels, selected, candidates, lag, names=None, parents=None):
    """Share of samples whose local-permutation partner (the tier's neighbour search on the seasonal phase and the
    selected formulations, standardized, with the Theiler window `lag`) differs in what each candidate depends on.
    {candidate: share} for the null candidates (members are not scored)."""
    from model_selection.preprocessing.seasonal import seasonal_phase
    from model_selection.preprocessing.transforms import prepare_series
    from model_selection.statistics.conditional_independence.cmi import standardize
    from model_selection.statistics.significance.neighborhood import compute_neighbor_index
    ok = np.all(np.isfinite(Q), axis=1)                          # the record's complete rows, as the pipeline
    names = list(con.series) if names is None else list(names)
    cols = [seasonal_phase(dates)[ok]] + [prepare_series(Q[ok, names.index(s)])[:, None] for s in selected]
    Z = standardize(np.hstack(cols))
    levels = levels[ok]
    t = np.flatnonzero(ok)
    nn, _ = compute_neighbor_index(Z, 1, time_positions=t, min_temporal_lag=int(round(lag)), workers=1)
    nn = np.asarray(nn)
    partner = nn[:, 0]
    partner = np.where(partner >= 0, partner, np.arange(partner.size))   # no partner: the sample keeps its value
    out = {}
    for c in candidates:
        key = relevant(con, c, levels, parents)
        if key is not None:
            out[c] = float(np.mean(key != key[partner]))
    return out


if __name__ == "__main__":
    import argparse
    from validation.fully_synthetic.construction import Construction
    ap = argparse.ArgumentParser()
    ap.add_argument("--basins", nargs="+", default=["01139000", "03140000", "07060710", "11124500", "12447390"])
    ap.add_argument("--years", type=int, default=5)
    ap.add_argument("--split", type=float, default=SPLIT)
    a = ap.parse_args()
    for g in a.basins:
        con = Construction(g)
        for split in (a.split,):
            for seed in (1, 2, 3, 4, 5):
                dates, Q, lev = realization(con, a.years, seed, split)
                cells = pd.Series([tuple(r) for r in lev]).value_counts()
                v = violations(con, dates, Q, lev, con.names[1:], ["R1", "R2", "N0"], 1)
                print(g, "split", split, "seed", seed, "cells", cells.size, "left out", int(np.isnan(Q[:, 0]).sum()),
                      "violations (share of samples)", {k: round(x, 5) for k, x in v.items()})

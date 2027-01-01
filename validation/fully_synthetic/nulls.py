"""The fully synthetic searches' null formulations (Appendix G, G.5.3, 'The search (C11)' and 'Conditional nulls
tested in a fixed round'), built on top of a realization of the construction (construction.realization).

  NU  an unconditional null: R1's member, the member most correlated with the observations, from an independent
      realization of the construction (its own seed stream). It has the member's whole law, its daily distribution,
      season and persistence included, and shares only the season with the observations. A negative control
      (Lipsitch, Tchetgen Tchetgen and Cohen, 2010); it keeps what surrogate data keep and more (Theiler et al.,
      1992). Null given any set, exactly.
  R1  a conditional null: the member's normal score plus independent noise (construction.py), null once its member
      is selected. Unchanged.
  R2  a conditional null, tested only in its fixed round (the selection fixed at all the members), never a search
      candidate: the mean of the members' flows times independent noise, built as the semi-synthetic R2
      (validation/truth.skewed_noise): gamma noise of mean one whose shape, 1.5 + 6.5 / (1 + y / y~), falls with the
      level y it multiplies (y~ that level's median positive value), driven by a Gaussian series with the
      persistence of the observations' normal score. Null given all the members, exactly.
  RF  the same construction from a search's final selection, tested in one round after that search, with the
      selection fixed at it. Null given that selection, exactly.

The construction's own R2 (normal-score mean) and N0 columns are still drawn by construction.realization, so every
other series, R1 included, is the same realization as before; they are dropped here.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from validation.fully_synthetic.construction import N_DAYS, Construction, _scores, calendar_day, realization

NU_STREAM, R2_STREAM, RF_STREAM = 7919, 104723, 130363
"""Seed streams of the independent draws (numpy SeedSequence entropy [seed, stream]): each null's randomness is
independent of the realization's and of the other nulls'."""
SEARCH_NULLS = ("R1", "NU")
"""The nulls that are candidates in the searches."""


def search_formulations(con: Construction) -> list[str]:
    """The searches' formulations: the members, then the search nulls."""
    return list(con.names[1:]) + list(SEARCH_NULLS)


def obs_lag1(con: Construction) -> np.ndarray:
    """Each calendar day's lag-one autocorrelation of the observations' normal score, r_d = (A_d M0(d-1))[0, 0]."""
    M0 = con.fit.corr()[:, :len(con.names), :len(con.names)]
    return np.array([(con.transition[d] @ M0[(d - 1) % N_DAYS])[0, 0] for d in range(N_DAYS)])


def persistent_gaussian(con: Construction, day: np.ndarray, rng) -> np.ndarray:
    """A periodic first-order autoregression with N(0, 1) margins and the observations' normal-score persistence
    (as construction._scores_transition draws the nulls' noises). 29 February repeats 28 February."""
    r = obs_lag1(con)
    x = rng.standard_normal(day.size)
    for t in range(1, day.size):
        if day[t] == day[t - 1]:
            x[t] = x[t - 1]
        else:
            rd = r[day[t]]
            x[t] = rd * x[t - 1] + math.sqrt(max(1 - rd * rd, 0.0)) * x[t]
    return x


def gamma_noise(level: np.ndarray, gauss: np.ndarray) -> np.ndarray:
    """The semi-synthetic redundant formulations' noise (validation/truth.skewed_noise): mean one, gamma, shape
    1.5 + 6.5 / (1 + level / median positive level), from the Gaussian driver's probabilities."""
    pos = level[level > 0]
    rel = level / np.median(pos) if pos.size else np.ones(level.size)
    shape = 1.5 + 6.5 / (1.0 + rel)
    u = np.clip(stats.norm.cdf(gauss), 1e-12, 1 - 1e-12)
    return stats.gamma.ppf(u, shape) / shape


def mean_times_noise(flows: np.ndarray, con: Construction, day: np.ndarray, rng) -> np.ndarray:
    """The mean of the given flows (columns) times independent gamma noise (R2, RF)."""
    level = np.asarray(flows, float).reshape(day.size, -1).mean(axis=1)
    return level * gamma_noise(level, persistent_gaussian(con, day, rng))


def nu_flow(con: Construction, day: np.ndarray, seed: int) -> np.ndarray:
    """NU: R1's member's flow in an independent realization of the construction (the same days)."""
    Zs, wet = _scores(con, day, np.random.default_rng([int(seed), NU_STREAM]))
    member = con.nulls["r1_member"]
    i = con.series.index(member)
    return con.flows(day, Zs[:, [i]], wet[:, [i]], names=[member])[:, 0]


def search_from(con: Construction, dates, Qcon: np.ndarray, seed: int, with_r2: bool = False):
    """(names, Q) from a realization of the construction (Qcon: flows of con.series, as realization returns): the
    observations, the members, R1 and NU (and R2 when with_r2, for its fixed round), the columns of Q in that
    order."""
    day = calendar_day(dates)
    names = list(con.names) + ["R1", "NU"]
    cols = [Qcon[:, con.series.index(n)] for n in con.names + ["R1"]] + [nu_flow(con, day, seed)]
    if with_r2:
        members = con.names[1:]
        cols.append(mean_times_noise(np.column_stack([Qcon[:, con.series.index(m)] for m in members]), con, day,
                                     np.random.default_rng([int(seed), R2_STREAM])))
        names.append("R2")
    return names, np.column_stack(cols)


def search_realization(con: Construction, years: int, seed: int, with_r2: bool = False):
    """(dates, names, Q): search_from on the construction's realization for `years` and `seed`."""
    dates, Qcon = realization(con, years, seed)
    names, Q = search_from(con, dates, Qcon, seed, with_r2)
    return dates, names, Q


def rf_flow(con: Construction, dates, flows_selected: np.ndarray, seed: int) -> np.ndarray:
    """RF for a search's final selection: the mean of the selected formulations' flows times independent noise."""
    day = calendar_day(dates)
    return mean_times_noise(flows_selected, con, day, np.random.default_rng([int(seed), RF_STREAM]))


def ff_search_from(con: Construction, dates, Qff: np.ndarray, seed: int, with_r2: bool = False, split=None):
    """(names, Q) for the free-form version (freeform_exact.realization's flows of con.series, independent samples):
    the observations, the members, R1 and NU (and R2 when with_r2). NU is R1's member in an independent draw of the
    version's latents, so it takes the member's two values with the member's probabilities, independent of
    everything; a sample left out of the record (every series missing) stays left out."""
    from validation.fully_synthetic import freeform_exact as FF
    split = FF.SPLIT if split is None else split
    n = len(dates)
    C = con.fit.corr().mean(axis=0)
    S = np.random.default_rng([int(seed), NU_STREAM]).standard_normal((n, C.shape[0])) @ np.linalg.cholesky(C).T
    member = con.nulls["r1_member"]
    j = con.names.index(member)
    vals = FF.year_quantile(con, member, np.array([0.5 * (1 - split), 1 - 0.5 * split]))
    nu = vals[(S[:, j] > stats.norm.ppf(1 - split)).astype(int)]
    nu = np.where(np.isfinite(Qff).all(axis=1), nu, np.nan)
    names = list(con.names) + ["R1", "NU"] + (["R2"] if with_r2 else [])
    cols = [Qff[:, con.series.index(x)] for x in con.names + ["R1"]] + [nu]
    if with_r2:
        cols.append(Qff[:, con.series.index("R2")])
    return names, np.column_stack(cols)


def ff_rf_flow(flows_selected: np.ndarray, seed: int) -> np.ndarray:
    """RF in the free-form version: the mean of the selected flows times the version's gamma noise (independent
    samples, as its R1 and R2; freeform_exact.gamma_noise)."""
    from validation.fully_synthetic import freeform_exact as FF
    level = np.asarray(flows_selected, float).reshape(len(flows_selected), -1).mean(axis=1)
    ok = np.isfinite(level)
    out = np.full(level.size, np.nan)
    out[ok] = level[ok] * FF.gamma_noise(level[ok], np.random.default_rng([int(seed), RF_STREAM]))
    return out


def exact_nulls(con: Construction, given) -> list[str]:
    """The search nulls exactly null given the set `given`, by construction: NU always, R1 once its member is in it,
    R2 once every member is (R2 only in its fixed round)."""
    out = ["NU"]
    if con.nulls["r1_member"] in given:
        out.append("R1")
    if all(m in given for m in con.names[1:]):
        out.append("R2")
    return [x for x in out if x not in given]

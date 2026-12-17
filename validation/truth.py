"""
True flows, observations and formulations of the known-answer suite at the
daily step (validation design, Section 3), built on the CAMELS SAC-SMA/Snow-17
runs calibrated on NLDAS forcing (sacsma/, select_runs.py).

Basin (one per basin, fixed)
  The true flow is one run of the model over the CAMELS record with the
  selected run's parameters, the basin's CAMELS daily NLDAS forcing and PET,
  from CAMELS's states on the first day. Its routed components fast, inter and
  base add up to it. A constant transmission loss L makes the true flow zero
  on the observed share of zero-flow days in the USGS record (its own
  quantile at that share; 0 in perennial basins); the loss is taken from base first, then inter, then
  fast, so the components still add up to the flow.

Realization (seed: a new draw of every independent error; the true flow and
weather stay fixed)
  obs  the true flow as a gauging station records it (rating_error): the
       flow is gauged every GAUGING_DAYS days with a Gaussian error in logs
       (95% limits from 25% at the lowest flows to 13% at the highest;
       Coxon et al., 2015); each water year's rating is a power law fitted
       by least squares in logs to the gaugings of that year and the
       RATING_YEARS - 1 before it (Venetis, 1970; Petersen-Overleir, 2004);
       the observed flow is that rating applied to the true flow: a
       systematic error within each rating, changing between ratings, that
       grows away from the gauged flows, above all for floods, which are
       rarely gauged. Then the systematic stage error of the recorded stage
       (Horner et al., 2018): a sensor offset held for each 30-day period
       between recalibrations, independent between periods, lognormal of
       mean one (95% half-width 8% of flow, the middle of their 4-12%; one
       share for all flows, a convention). Independent errors of the
       recorded stage are left out (negligible, ibid.). The rating's
       coefficients are linear in the Gaussian gauging errors, so each
       day's log error is exactly Gaussian with a known variance
       (rating_error_moments). Zero where the true flow is zero; missing on
       the days the observed record is missing
  F1   the model rerun on precipitation with storm timing errors and
       amplitude errors, with the
       melt factors in error (one lognormal factor), and persistent
       multiplicative error in its base component. A storm is a run of days
       with at least 1 mm. Its timing error is drawn in hours (uniform, up to
       TIMING_HOURS either way), and with rain taken as even within each day
       (as the daily forcing is), that fraction of each of its days' rain
       moves to the neighbouring day: at the daily step a timing error
       matters only where it carries rain across a day boundary. Its
       amplitude error is a mean-one lognormal factor.
  F1E  F1 with PET too high (times PET_HIGH): an error acting through storage
  F2   the base component of the true flow with persistent multiplicative error
       (informative="component"); F2T (informative="total", the default) is
       the total flow of a model whose groundwater is good: F3's fast and
       inter components plus F2's baseflow
  F3   the model rerun with a slower unit hydrograph (scale times 1.5) on
       precipitation with storm-level undercatch
  F4   a centred 7-day moving average of F3
  P    the inter component with persistent multiplicative error: information
       beyond every formulation (informative="component"); PT
       (informative="total", the default) is the total flow of a model that
       represents interflow well: F1's fast and base components (with F1's
       baseflow error) plus P's interflow. Competing models simulate total
       flow, so the general structures use PT and F2T; the bare components
       serve the structures where components are the point (E6's fractional
       components, E4's composites, a near-degenerate stress case).
  N0   the model run on weather from outside the tested record: each water
       year of the record (n0_record, complete water years from 1 October)
       takes the weather of a water year drawn at random, with replacement,
       from the complete years outside the record, date for date (29
       February from 28 February where the source year has none); the run
       starts N0_WARMUP_YEARS water years earlier, on weather drawn the same
       way, so that N0's state at the start of the record owes nothing to
       the true flow's. It carries the transmission loss. Exactly null given
       the seasonal phase: no year of the record contributes its own weather,
       and the draw is independent of the record (a block bootstrap of
       whole water years; Efron and Tibshirani, 1993). The smaller the pool,
       the more years repeat and the less year-to-year variety N0 has, so N0
       is built for 10- and 20-year records only. Missing outside the record.
  N1, N2, N4  g = F1; 0.7 F1 + 0.3 F2; 0.4 F1 + 0.2 F2 + 0.3 F3 + 0.1 F4;
       times persistent noise whose skewness rises with g: null given {F1},
       {F1, F2} and {F1, F2, F3, F4} by construction. The noise's
       e-folding time is that of the true flow's own anomalies (square-root
       scale, seasonal cycle removed): a whole model's error persists as long
       as the flow does. Not F1's error, which would follow the
       construction's own choices, nor a real model's error against the
       observations, whose persistence counts its biases as persistence.
  Every rerun carries the loss L, as the true flow does. The constructions,
  weights and error sizes are those of the hourly harness
  (scripts/diagnostics/hourly_basin.py), with each correlated error's
  persistence taken from what it stands for in the basin (ERRORS): the
  baseflow errors of F1 and F2 that of the true base component's anomalies
  (seasonal cycle removed), P's that of the true inter component's; short in
  a flashy basin, long in a slow one. Systematic errors (biases, the ratings,
  the stage offsets) are separate components, not persistence. The harness's
  additive errors are left out: the observation error comes from the gauging
  process, and P and the nulls carry multiplicative errors only.

Draw (redraw): a new draw of a null candidate's own noise only (for N0, a
new shuffle), within a realization.

Usage, from the repository root (one realization, timed, with a summary):
  python -m validation.truth --exe EXE --runs sacsma_runs_nldas --daily DAILY_ZIP \
      --gauge 07060710 --seed 1
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import gamma as gamma_dist, norm

from validation.sacsma.model import _start, observed_flow, read_daily_forcing, run_model, selected_run
from validation.signatures import seasonal_cycle

ERRORS = {        # (the component whose persistence the error takes, size); sizes from hourly_basin.py
    "F1_base": ("base", 0.15),
    "F2": ("base", 0.20),
    "P": ("inter", 0.30),
}
STORM_MM = 1.0            # a wet day: at least 1 mm (CAMELS low-precipitation threshold; Addor et al., 2017)
STORM_SCALE_SD = 0.3      # F1 storm amplitude error (lognormal sd, mean one), as in the harness
TIMING_HOURS = 3          # F1 storm timing error, uniform up to 3 hours either way, as in the harness
UNDERCATCH = (-0.1, 0.3)  # F3 storm-level undercatch (lognormal mean, sd), as in the harness
MELT_SD = 0.2             # F1 melt-factor error (lognormal sd)
PET_HIGH = 1.1            # F1E: PET too high (a 23% flow loss in 07060710; one level, the E5 control)
UH_SLOW = 1.5             # F3: unit-hydrograph scale, as the harness's 3 to 4.5 hours
MA_DAYS = 7               # F4: a weekly moving average, as in the harness
N0_WARMUP_YEARS = 5       # N0: water years of shuffled weather run before the record, so that N0's starting
                          # state is independent of the true flow's (measured by n0_check)
STAGE_PERIOD_DAYS = 30   # systematic stage error: sensors recalibrated every 30 days (Horner et al., 2018)
STAGE_95 = 0.08           # its 95% half-width as a share of daily flow: the middle of 4-12% (Horner et al., 2018)
                          # [convention: one share for all flows]
GAUGING_DAYS = 42         # a gauging every 6 weeks: USGS visits each station "on an interval of 6 weeks or less" (USGS)
GAUGING_95 = (0.25, 0.13) # gauging error, 95% limits at the lowest and highest flows (Coxon et al., 2015)
RATING_YEARS = 3          # each water year's rating uses that year's and the two previous years' gaugings [convention]
INFORMATIVE = {"total": {"F2": "F2T", "P": "PT"}, "component": {"F2": "F2", "P": "P"}}
"""The series name of the roles F2 and P in each variant (realization's `informative`)."""
NULL_WEIGHTS = {"N1": {"F1": 1.0}, "N2": {"F1": 0.7, "F2": 0.3},
                "N4": {"F1": 0.4, "F2": 0.2, "F3": 0.3, "F4": 0.1}}
NULLS = {"N0": [], "N1": ["F1"], "N2": ["F1", "F2"], "N4": ["F1", "F2", "F3", "F4"]}
"""Each null candidate and the formulations given which it is null (roles: F2 is the variant's F2 or
F2T, P its P or PT; see INFORMATIVE)."""
EXTRAS = {"NL1": ["F1"], "MEAN": ["P", "F2"]}
"""Optional series (realization's `extras`), each with the formulations (roles) given which it adds
nothing by construction. NL1: a convex function of F1 times the nulls' noise, null given F1 and nonlinear
in it, so that a linear removal of F1 leaves part of NL1's dependence on F1 (the cascade's validity when
the dependence on the selected set is nonlinear). MEAN: the mean of the two informative total-flow models,
(P + F2) / 2, an exact function of them, so that {P, MEAN} and {F2, MEAN} carry exactly the information of
{P, F2} (the backward pass, exact alternative sets, a selected formulation wrongly called distinct). Not
in the default set: each experiment adds only the series its claim needs."""
POWER = {"P_given_F1": ("P", ["F1"]), "P_given_F1-4": ("P", ["F1", "F2", "F3", "F4"])}
"""Power cases: the candidate and the formulations it is tested beyond (roles, as NULLS)."""


def ar1(rng, n, efold_days):
    """Stationary Gaussian AR(1) of unit variance with the given e-folding time (days)."""
    phi = float(np.exp(-1.0 / efold_days))
    e = rng.standard_normal(n) * np.sqrt(1.0 - phi ** 2)
    e[0] = rng.standard_normal()
    return lfilter([1.0], [1.0, -phi], e)


def skewed_noise(rng, n, level, persistence):
    """Persistent multiplicative noise of mean 1 whose skewness rises with level: a Gaussian series with
    total flow's correlogram (validation.persistence; the noise stands for a formulation's error) through
    the gamma distribution whose shape falls from 8 at low levels to 1.5 at high levels
    (hourly_basin._skewed_noise). The gamma transform lowers the correlation slightly; it is not corrected."""
    u = norm.cdf(persistence.gaussian(rng, "flow")[:n])
    rel = level / np.median(level[level > 0]) if np.any(level > 0) else np.ones(n)
    shape = 1.5 + 6.5 / (1.0 + rel)
    return gamma_dist.ppf(np.clip(u, 1e-12, 1 - 1e-12), shape) / shape


def lose(fast, inter, base, loss):
    """Components after a constant loss per day, taken from base first, then inter, then fast."""
    if loss <= 0:
        return fast, inter, base
    b = np.clip(base - loss, 0, None)
    rest = np.clip(loss - base, 0, None)
    i = np.clip(inter - rest, 0, None)
    rest = np.clip(rest - inter, 0, None)
    f = np.clip(fast - rest, 0, None)
    return f, i, b


class Basin:
    """One basin's model, forcing and true flow (module docstring)."""

    def __init__(self, exe, runs, daily, gauge):
        self.exe, self.gauge = exe, gauge
        self.run_info = selected_run(runs, gauge)
        f, (self.lat, self.elev, area) = read_daily_forcing(daily, gauge, "nldas")
        self.area_km2 = area / 1e6
        camels = self.run_info["camels"]
        s0 = max(camels.index[0], self.run_info["states"].index[0]) + pd.Timedelta(days=1)
        self.forcing = f.join(camels.PET.rename("pet"), how="inner").loc[s0:]
        self.dates = self.forcing.index
        self.init = _start(self.run_info, s0)
        self.params = dict(self.run_info["params"])
        obs = observed_flow(daily, gauge, self.area_km2, self.dates)   # the USGS record (observed_flow)
        self.observed = obs.notna().to_numpy()
        self.zero_share = float((obs[self.observed] == 0).mean())
        raw = self.run()
        self.camels_nse = _nse(camels.MOD_RUN.reindex(self.dates).to_numpy(), raw.flow.to_numpy())
        self.loss = float(np.quantile(raw.flow, self.zero_share)) if self.zero_share > 0 else 0.0
        fast, inter, base = lose(raw.fast.to_numpy(), raw.inter.to_numpy(), raw.base.to_numpy(), self.loss)
        self.truth = pd.DataFrame({"flow": fast + inter + base, "fast": fast, "inter": inter, "base": base},
                                  index=self.dates)
        self.mean_flow = float(self.truth.flow.mean())
        doy = np.minimum(self.dates.dayofyear.to_numpy(), 365)
        self.efold = {}
        for c in ("base", "inter"):                         # persistence of each component's anomalies
            v = self.truth[c].to_numpy()
            self.efold[c] = max(efold_time(v - seasonal_cycle(v, doy)), 0.5) if v.std() > 0 else 0.5
        # A whole model's error persists as long as the flow it is an error of: the true flow's anomalies on
        # the square-root scale (the analysis scale), seasonal cycle removed. Not a real model's error against
        # the observations, whose persistence counts its biases (infinitely persistent) as persistence.
        q = np.sqrt(self.truth.flow.to_numpy())
        self.efold["flow"] = max(efold_time(q - seasonal_cycle(q, doy)), 0.5)
        wet = self.forcing.prcp.to_numpy() >= STORM_MM
        start = wet & ~np.r_[False, wet[:-1]]
        self.storm = np.where(wet, np.cumsum(start) - 1, -1)       # storm id of each wet day, -1 otherwise
        self.n_storms = int(start.sum())

    def run(self, params=None, forcing=None):
        return run_model(self.exe, self.gauge, params or self.params, self.forcing if forcing is None else forcing,
                         self.lat, self.elev, self.area_km2, self.init)

    def rerun(self, params=None, forcing=None):
        """A rerun's components after the basin's loss."""
        r = self.run(params, forcing)
        return lose(r.fast.to_numpy(), r.inter.to_numpy(), r.base.to_numpy(), self.loss)


def _nse(o, s):
    m = np.isfinite(o) & np.isfinite(s)
    return float(1 - ((s[m] - o[m]) ** 2).sum() / ((o[m] - o[m].mean()) ** 2).sum())


def _storm_precip(b, rng, hours=0, sd=STORM_SCALE_SD, mean=None):
    """Precipitation with each storm scaled by a lognormal factor (mean one unless mean, the log
    mean, is given) and given a timing error of up to `hours` either way, by moving that fraction
    of each of its days' rain to the neighbouring day (module docstring, F1); days below STORM_MM
    unchanged."""
    p = b.forcing.prcp.to_numpy()
    k = max(b.n_storms, 1)
    scale = rng.lognormal(-sd ** 2 / 2 if mean is None else mean, sd, size=k)
    tau = rng.uniform(-hours, hours, size=k) if hours else np.zeros(k)
    out = np.where(b.storm >= 0, 0.0, p)
    days = np.flatnonzero(b.storm >= 0)
    s = b.storm[days]
    v = p[days] * scale[s]
    frac = np.abs(tau[s]) / 24.0
    np.add.at(out, days, v * (1.0 - frac))
    np.add.at(out, np.clip(days + np.sign(tau[s]).astype(int), 0, p.size - 1), v * frac)
    return out


def _null(rng, g, persistence):
    return g * skewed_noise(rng, g.size, g, persistence)


def convex(x):
    """NL1's function of F1: (x / m)^2 m, m the mean of x; convex, of the same scale as x."""
    m = float(np.nanmean(x))
    return x * x / m if m > 0 else x


def extra_series(name, forms, rng, persistence):
    """An optional series (EXTRAS) from the realization's formulations `forms` (roles: F1, F2, P ...)."""
    if name == "NL1":
        return _null(rng, convex(forms["F1"]), persistence)
    if name == "MEAN":
        return 0.5 * (forms["P"] + forms["F2"])
    raise ValueError(f"unknown extra series {name!r}; known: {sorted(EXTRAS)}")


def efold_time(x, max_lag=365):
    """E-folding time (days) of a series: the lag at which its autocorrelation first falls to 1/e,
    interpolated between lags; missing values left out of each lag's pairs."""
    x = np.asarray(x, float)
    x = x - np.nanmean(x)
    prev = 1.0
    for k in range(1, max_lag + 1):
        a, c = x[k:], x[:-k]
        m = np.isfinite(a) & np.isfinite(c)
        r = float(np.corrcoef(a[m], c[m])[0, 1]) if m.sum() > 30 else np.nan
        if not np.isfinite(r) or r <= 1 / np.e:
            return float(k - 1 + (prev - 1 / np.e) / (prev - r)) if np.isfinite(r) and prev > r else float(k)
        prev = r
    return float(max_lag)


def complete_water_years(dates):
    wy = (dates.year + (dates.month >= 10)).to_numpy()
    return [int(y) for y in np.unique(wy) if (wy == y).sum() >= 365 and dates[wy == y][0].month == 10
            and dates[wy == y][0].day == 1], wy


def pooled_forcing(b, rng, record, warmup_years=N0_WARMUP_YEARS, pool=None):
    """Forcing for the water years of `record` (first, last), each with the weather of a complete
    water year outside the record drawn with replacement, preceded by warmup_years years drawn the
    same way (module docstring, N0)."""
    full, _ = complete_water_years(b.dates)
    first, last = record
    if first not in full or last not in full or last < first:
        raise ValueError(f"the N0 record must be complete water years of the basin's record: {record}")
    if pool is None:
        pool = [y for y in full if y < first or y > last]
    if not pool:
        raise ValueError("no complete water years outside the N0 record")
    dates = pd.date_range(pd.Timestamp(year=first - 1 - warmup_years, month=10, day=1),
                          pd.Timestamp(year=last, month=9, day=30), freq="D")
    wy = (dates.year + (dates.month >= 10)).to_numpy()
    src = {y: int(rng.choice(pool)) for y in np.unique(wy)}
    sy = np.array([src[y] for y in wy]) - np.asarray(dates.month >= 10, int)   # calendar year of the source
    leap = (sy % 4 == 0) & ((sy % 100 != 0) | (sy % 400 == 0))
    day = np.where((dates.month == 2) & (dates.day == 29) & ~leap, 28, dates.day)
    f = b.forcing.reindex(pd.to_datetime(dict(year=sy, month=dates.month, day=day)))
    f.index = dates
    return f


def n0_series(b, rng, record, pool=None):
    """N0 on the basin's dates: the model on pooled_forcing, after the loss, missing outside `record`
    (pool: the source years, by default those outside the record)."""
    f = pooled_forcing(b, rng, record, pool=pool)
    r = run_model(b.exe, b.gauge, b.params, f, b.lat, b.elev, b.area_km2, b.init)
    fa, ia, ba = lose(r.fast.to_numpy(), r.inter.to_numpy(), r.base.to_numpy(), b.loss)
    return pd.Series(fa + ia + ba, index=f.index).reindex(b.dates).to_numpy()


def _gaugings(truth, dates, observed, phase):
    """The gauging days (every GAUGING_DAYS days from `phase`, on observed days with flow) and, for each
    water year, the gaugings its rating is fitted to: those of that year and the RATING_YEARS - 1 before
    it, at least 3; with fewer the last rating stays in force, and years before the first rating take it."""
    n = truth.size
    days = np.arange(phase, n, GAUGING_DAYS)
    days = days[observed[days] & (truth[days] > 0)]
    wy = (dates.year + (dates.month >= 10)).to_numpy()
    years = np.unique(wy)
    sets, last = {}, None
    for y in years:
        use = (wy[days] <= y) & (wy[days] > y - RATING_YEARS)
        if use.sum() >= 3:
            last = use
        sets[y] = last                                   # fewer than 3: the last rating stays in force
    first = next(u for u in sets.values() if u is not None)
    return days, wy, {y: first if u is None else u for y, u in sets.items()}


def gauging_sd(truth, q):
    """Log sd of the gauging error at flows q: 95% half-width linear in the flow's percentile among the
    positive true flows, from GAUGING_95[0] at the lowest to GAUGING_95[1] at the highest."""
    pct = (np.searchsorted(np.sort(truth[truth > 0]), q) + 0.5) / max((truth > 0).sum(), 1)
    return (GAUGING_95[0] + (GAUGING_95[1] - GAUGING_95[0]) * pct) / 1.959964


def rating_error(truth, dates, observed, rng):
    """Observed flow from a simulated gauging record (module docstring, obs). Returns the observed
    flow (NaN where the record is missing) and the gauging days."""
    n = truth.size
    days, wy, sets = _gaugings(truth, dates, observed, int(rng.integers(0, GAUGING_DAYS)))
    q = truth[days]
    gauged = q * np.exp(gauging_sd(truth, q) * rng.standard_normal(q.size))
    out = np.zeros(n)
    for y, use in sets.items():
        fit = np.polyfit(np.log(q[use]), np.log(gauged[use]), 1)          # log gauged on log true
        k = (wy == y) & (truth > 0)
        out[k] = np.exp(np.polyval(fit, np.log(truth[k])))
    start = int(rng.integers(0, STAGE_PERIOD_DAYS))
    period = (np.arange(n) + start) // STAGE_PERIOD_DAYS
    s = STAGE_95 / 1.959964
    out = out * np.exp(s * rng.standard_normal(period.max() + 1)[period] - s ** 2 / 2)
    return np.where(observed, out, np.nan), days


def rating_error_moments(truth, dates, observed):
    """Exact per-day moments of the observed flow O of rating_error, over its random draws: (E[sqrt O],
    E[O]); 0 where the true flow is 0. Given the gauging phase, the fitted rating's intercept and slope are
    linear in the Gaussian gauging errors, so they are Gaussian with mean (0, 1) and covariance
    (X'X)^-1 X' D X (X'X)^-1 (X: 1 and the log true flows of the rating's gaugings; D: their gauging
    variances). The log error on a day of log true flow x is then Gaussian with mean 0 and variance
    (1, x) C (1, x)', plus the stage offset's log error, Gaussian with mean -s^2/2 and variance s^2 and
    independent of it. E[O^p] = Q^p exp(p m + p^2 v / 2), averaged over the GAUGING_DAYS equally likely
    phases."""
    n = truth.size
    pos = truth > 0
    x = np.where(pos, np.log(np.where(pos, truth, 1.0)), 0.0)
    s2 = (STAGE_95 / 1.959964) ** 2
    e1, e2 = np.zeros(n), np.zeros(n)
    for phase in range(GAUGING_DAYS):
        days, wy, sets = _gaugings(truth, dates, observed, phase)
        lq = np.log(truth[days])
        d = gauging_sd(truth, truth[days]) ** 2
        v = np.zeros(n)
        for y, use in sets.items():
            X = np.column_stack([np.ones(use.sum()), lq[use]])
            A = np.linalg.solve(X.T @ X, X.T)
            C = (A * d[use]) @ A.T
            k = (wy == y) & pos
            v[k] = C[0, 0] + 2 * C[0, 1] * x[k] + C[1, 1] * x[k] ** 2
        m, v = -s2 / 2, v + s2
        e1 += np.exp(0.5 * m + 0.125 * v)
        e2 += np.exp(m + 0.5 * v)
    q = np.where(pos, truth, 0.0)
    return np.sqrt(q) * e1 / GAUGING_DAYS, q * e2 / GAUGING_DAYS


def realization(b: Basin, seed: int, n0_record=None, informative="total", extras=(), p_error=None):
    """One realization (module docstring): (BasinData, info), where info holds what redraw needs
    and info["names"] the series name of each role (INFORMATIVE). n0_record: the (first, last) water
    years N0 is built for; None leaves N0 out. informative: "total" (PT, F2T) or "component" (P, F2).
    extras: optional series (EXTRAS), drawn after all the others, so that the default series of a seed
    are the same with or without them. p_error: the size of P's error (C2's steps; ERRORS["P"] when None);
    the random draws are the same, so the steps of one seed differ only in that size."""
    names = INFORMATIVE[informative]
    from model_selection.io.basin import BasinData
    rng = np.random.default_rng(seed)
    n = len(b.dates)
    truth = b.truth.flow.to_numpy()
    obs, gaugings = rating_error(truth, b.dates, b.observed, rng)
    # F1 and F1E: storm timing and amplitude errors, melt factors in error, persistent base error.
    p1 = _storm_precip(b, rng, hours=TIMING_HOURS)
    melt = float(rng.lognormal(0.0, MELT_SD))
    par1 = dict(b.params, mfmax=b.params["mfmax"] * melt, mfmin=b.params["mfmin"] * melt)
    from validation import persistence as PER
    per = PER.of(b)
    c, s = ERRORS["F1_base"]
    base_err = per.lognormal(rng, c, s)
    f1 = b.forcing.assign(prcp=p1)
    fa1, ia1, ba1 = b.rerun(par1, f1)
    F1 = fa1 + ia1 + ba1 * base_err
    fa, ia, ba = b.rerun(par1, f1.assign(pet=f1.pet * PET_HIGH))
    F1E = fa + ia + ba * base_err
    # F2: base component with persistent error.
    c, s = ERRORS["F2"]
    F2 = b.truth.base.to_numpy() * per.lognormal(rng, c, s)
    # F3: slower unit hydrograph, storm-level undercatch; F4: its weekly moving average.
    p3 = _storm_precip(b, rng, sd=UNDERCATCH[1], mean=UNDERCATCH[0])
    fa3, ia3, ba3 = b.rerun(dict(b.params, unit_scale=b.params["unit_scale"] * UH_SLOW), b.forcing.assign(prcp=p3))
    F3 = fa3 + ia3 + ba3
    F4 = pd.Series(F3).rolling(MA_DAYS, center=True, min_periods=1).mean().to_numpy()
    # P: inter component with persistent error.
    c, s = ERRORS["P"]
    if p_error is not None:                          # C2's steps: P's error size (ERRORS["P"] by default)
        s = float(p_error)
    inter = b.truth.inter.to_numpy()
    P = inter * per.lognormal(rng, c, s)
    if informative == "total":                       # total-flow models carrying the same unique information
        F2 = fa3 + ia3 + F2
        P = fa1 + P + ba1 * base_err
    # Nulls.
    forms = {"F1": F1, "F2": F2, "F3": F3, "F4": F4}
    g = {name: sum(c * forms[f] for f, c in w.items()) for name, w in NULL_WEIGHTS.items()}
    nulls = {name: _null(rng, g[name], per) for name in g}
    if n0_record is not None:
        nulls = {"N0": n0_series(b, rng, n0_record), **nulls}
    roles = {"F1": F1, "F2": F2, "P": P}
    nulls.update({name: extra_series(name, roles, rng, per) for name in extras})
    s_ = lambda v: pd.Series(np.where(np.isnan(v), np.nan, np.clip(v, 0.0, None)), index=b.dates)
    series = {"F1": F1, "F1E": F1E, names["F2"]: F2, "F3": F3, "F4": F4, names["P"]: P, **nulls}
    data = BasinData(gage=f"{b.gauge}_r{seed}", formulations={k: s_(v) for k, v in series.items()},
                     obs=pd.Series(obs, index=b.dates))
    g = {**g, **({"NL1": convex(F1)} if "NL1" in extras else {})}
    return data, {"g": g, "persistence": per, "basin": b, "n0_record": n0_record, "melt_factor": melt,
                  "gaugings": gaugings, "names": names}


def redraw(data, info, name, seed):
    """A new draw of null candidate `name`'s own noise (N0: a new shuffle) within the realization
    (data, info)."""
    from model_selection.io.basin import BasinData
    rng = np.random.default_rng(seed)
    forms = dict(data.formulations)
    if name == "N0":
        v = n0_series(info["basin"], rng, info["n0_record"])
    else:
        v = _null(rng, info["g"][name], info["persistence"])
    forms[name] = pd.Series(np.where(np.isnan(v), np.nan, np.clip(v, 0.0, None)), index=data.obs.index)
    return BasinData(gage=data.gage, formulations=forms, obs=data.obs)


def n0_check(b, draws, record, seed=0):
    """Whether N0's construction is null given the season, checked by statistics outside the
    framework, over `draws` draws, on the N0 record: the correlation of N0 with the true flow after
    removing each series' seasonal cycle (mean at each day of year, within 15 days) on the
    square-root scale; the correlation of their seasonal percentiles (each day's rank among the
    values within h days of its day of year, h = 15, 7 and 3: the narrower the window, the less of
    the season it leaves); and the correlation of water-year means. Null by construction means each
    mean over draws equals the control's: the same statistic between two series built the same way
    from disjoint pools of years (odd and even water years), which are independent of each other,
    so the control shows what the statistic itself does under the null. Also the standard deviation
    of water-year means of N0 and of the true flow (their year-to-year variety). Returns a
    DataFrame with one row per draw."""
    rng = np.random.default_rng(seed)
    full, wy_all = complete_water_years(b.dates)
    k = (wy_all >= record[0]) & (wy_all <= record[1])
    t = b.truth.flow.to_numpy()[k]
    doy = np.minimum(b.dates.dayofyear.to_numpy(), 365)[k]
    wy = wy_all[k]
    anom = lambda v: np.sqrt(v) - seasonal_cycle(np.sqrt(v), doy)
    windows = {h: [np.abs((doy - d_ + 182) % 365 - 182) <= h for d_ in range(1, 366)] for h in (15, 7, 3)}

    def percentile(v, h):
        out = np.empty(v.size)
        for d_ in range(1, 366):
            i = doy == d_
            if i.any():
                w = windows[h][d_ - 1]
                out[i] = np.searchsorted(np.sort(v[w]), v[i]) / w.sum()
        return out
    yearly = lambda v: pd.Series(v).groupby(wy).mean().to_numpy()
    corr = lambda x, y: float(np.corrcoef(x, y)[0, 1])

    def stats(x, y):
        out = {"r_daily": corr(anom(x), anom(y)), "r_yearly": corr(yearly(anom(x)), yearly(anom(y)))}
        out.update({f"r_pct{h}": corr(percentile(x, h), percentile(y, h)) for h in (15, 7, 3)})
        return out
    odd, even = [y for y in full if y % 2], [y for y in full if y % 2 == 0]
    rows = []
    for _ in range(draws):
        n0 = n0_series(b, rng, record)[k]
        ca = n0_series(b, rng, record, pool=odd)[k]           # the control: two series from disjoint pools
        cb = n0_series(b, rng, record, pool=even)[k]
        row = stats(n0, t)
        row.update({"control_" + c: v for c, v in stats(ca, cb).items()})
        row.update(sd_yearly_n0=float(yearly(n0).std()), sd_yearly_truth=float(yearly(t).std()))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--daily", required=True)
    ap.add_argument("--gauge", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--csv", default=None, help="write the realization (obs and every series) to this file")
    ap.add_argument("--n0-record", type=int, nargs=2, default=None, metavar=("FIRST", "LAST"),
                    help="water years N0 is built for (10 or 20 years); without it N0 is left out")
    ap.add_argument("--n0-check", type=int, default=0, help="check N0's construction over this many draws")
    ap.add_argument("--extras", nargs="*", default=[], choices=sorted(EXTRAS),
                    help="optional series to add (EXTRAS): NL1, MEAN")
    ap.add_argument("--informative", default="total", choices=sorted(INFORMATIVE),
                    help="total-flow informative candidates (PT, F2T) or bare components (P, F2)")
    a = ap.parse_args()
    if a.n0_check:
        b = Basin(a.exe, a.runs, a.daily, a.gauge)
        t0 = time.time()
        r = n0_check(b, a.n0_check, a.n0_record)
        print(f"{a.gauge}: N0 against the true flow over water years {a.n0_record[0]}-{a.n0_record[1]}, seasonal "
              f"cycle removed, {a.n0_check} draws ({time.time() - t0:.0f} s); mean over draws (standard error), "
              f"sd of one draw:")
        print("  statistic     N0 with the true flow         control: two series from disjoint pools of years")
        for c in ("r_daily", "r_pct15", "r_pct7", "r_pct3", "r_yearly"):
            x, y = r[c], r["control_" + c]
            print(f"  {c:12s} {x.mean():+.4f} ({x.std() / np.sqrt(len(r)):.4f}), sd {x.std():.4f}    "
                  f"{y.mean():+.4f} ({y.std() / np.sqrt(len(r)):.4f}), sd {y.std():.4f}")
        print("  N0 is null when its means match the control's: the control's two series are independent, so it "
              "shows what each statistic does under the null")
        print(f"  year-to-year variety: sd of water-year means, N0 {r.sd_yearly_n0.mean():.3f} (mean over draws), "
              f"true flow {r.sd_yearly_truth.iloc[0]:.3f} mm/day")
        return
    t0 = time.time()
    b = Basin(a.exe, a.runs, a.daily, a.gauge)
    t1 = time.time()
    data, info = realization(b, a.seed, a.n0_record, a.informative, a.extras)
    t2 = time.time()
    tr = b.truth
    print(f"{a.gauge}: {b.dates[0].date()} to {b.dates[-1].date()} ({len(b.dates)} days); true flow against "
          f"CAMELS NSE {b.camels_nse:.4f}; observed zero-flow share {b.zero_share:.3f}, true flow's "
          f"{(tr.flow.to_numpy() == 0).mean():.3f}, loss {b.loss:.3f} mm/day; "
          f"fast / inter / base shares {tr.fast.sum() / tr.flow.sum():.2f} / {tr.inter.sum() / tr.flow.sum():.2f} / "
          f"{tr.base.sum() / tr.flow.sum():.2f}; melt factor {info['melt_factor']:.2f}")
    print(f"  time: basin {t1 - t0:.1f} s, realization {t2 - t1:.1f} s")
    o = data.obs.to_numpy()
    print(f"  obs: NSE against the true flow {_nse(tr.flow.to_numpy(), o):.3f}, zero share "
          f"{np.nanmean(o == 0):.3f}, missing {np.isnan(o).mean():.3f}; {len(info['gaugings'])} gaugings; "
          f"persistent errors: each with its component's correlogram (validation.persistence); share of the "
          f"embeddings clipped: " + ", ".join(f"{k} {info['persistence'].embedding(k).clipped:.3f}"
                                                for k in ("base", "inter", "flow")))
    t = tr.flow.to_numpy()
    ok = np.isfinite(o) & (t > 0)
    r = o[ok] / t[ok]
    pct = (np.argsort(np.argsort(t[ok])) + 0.5) / ok.sum()
    print("  observed / true flow by flow level (2.5%, median, 97.5%; 95% width):")
    for lab, lo, hi in (("lowest 5%", 0, .05), ("5-25%", .05, .25), ("25-75%", .25, .75), ("75-95%", .75, .95),
                        ("95-99%", .95, .99), ("top 1%", .99, 1.01)):
        x = r[(pct >= lo) & (pct < hi)]
        a_, m_, z_ = np.quantile(x, [0.025, 0.5, 0.975])
        print(f"    {lab:10s} {a_:.3f} {m_:.3f} {z_:.3f}  width {100 * (z_ - a_):.0f}%")
    print("  series: NSE against obs, correlation with obs, mean ratio to obs, zero share")
    for k, v in data.formulations.items():
        x = v.to_numpy()
        m = np.isfinite(o) & np.isfinite(x)
        print(f"    {k:4s} {_nse(o, x):7.3f} {np.corrcoef(o[m], x[m])[0, 1]:6.3f} {x[m].mean() / o[m].mean():6.3f} "
              f"{(x[np.isfinite(x)] == 0).mean():6.3f}")
    if a.csv:
        pd.DataFrame({"obs": data.obs, "truth": tr.flow, **data.formulations}).to_csv(a.csv, float_format="%.5f")
        print(f"wrote {a.csv}")


if __name__ == "__main__":
    main()

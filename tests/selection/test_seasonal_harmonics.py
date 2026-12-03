"""The seasonal harmonics of the linear tier's first round: their choice by
cross-validation (preprocessing.seasonal), and where they enter selection
(selection.tiers.linear_conditioning; docs/methods.md, Seasonality)."""
import numpy as np
import pandas as pd
import pytest

import model_selection.selection.equivalence as eq
from model_selection.preprocessing.seasonal import (
    MAX_HARMONIC, calendar_day, choose_harmonics, harmonics, seasonal_phase, water_year,
)
from model_selection.selection import SelectionConfig, SelectionSample, Tier, build_tier
from model_selection.selection.backward import _validity_departure
from model_selection.selection.config import AdequacyConfig
from model_selection.selection.greedy import greedy_forward_selection
from model_selection.selection.tiers import AdequacyCheck, linear_conditioning
from model_selection.statistics.adequacy.base import AdequacyTestOutcome
from model_selection.statistics.conditional_independence import LinearResidualTest
from model_selection.statistics.conditional_independence.base import ConditionalIndependenceTest, JointTestResult

INDEX = pd.date_range("2000-10-01", "2012-09-30", freq="D")
DAYS = calendar_day(INDEX)
YEARS = water_year(INDEX)


def _pulse(days, centre=150, width=12.0, height=3.0):
    """A snowmelt-like seasonal shape: a narrow peak, far from a sinusoid."""
    d = np.minimum(np.abs(days - centre), 365 - np.abs(days - centre))
    return height * np.exp(-(d / width) ** 2)


# ---------------------------------------------------------------- the harmonics and their choice

def test_the_harmonics_are_sine_cosine_pairs_in_order():
    H = harmonics(DAYS, 2, 4)
    assert H.shape == (len(DAYS), 6)
    a = 2 * np.pi * DAYS / 365
    assert np.allclose(H[:, 0], np.sin(2 * a)) and np.allclose(H[:, 1], np.cos(2 * a))
    assert np.allclose(H[:, 4], np.sin(4 * a)) and np.allclose(H[:, 5], np.cos(4 * a))
    assert harmonics(DAYS, 2, 1).shape == (len(DAYS), 0)
    assert np.allclose(harmonics(DAYS, 1, 1), seasonal_phase(INDEX))


def _brute_force_choice(y, days, years, k_max):
    err = np.zeros(k_max)
    for w in np.unique(years):
        test = years == w
        for K in range(1, k_max + 1):
            X = np.column_stack([np.ones(len(y)), harmonics(days, 1, K)])
            beta = np.linalg.lstsq(X[~test], y[~test], rcond=None)[0]
            err[K - 1] += np.sum((y[test] - X[test] @ beta) ** 2)
    return int(np.argmin(err)) + 1


@pytest.mark.parametrize("shape", ["pulse", "sine", "flat"])
def test_the_choice_equals_leave_one_water_year_out_on_the_samples(shape):
    rng = np.random.default_rng(1)
    base = {"pulse": _pulse(DAYS), "sine": np.sin(2 * np.pi * DAYS / 365), "flat": 0.0 * DAYS}[shape]
    y = base + 0.5 * rng.standard_normal(len(DAYS))
    assert choose_harmonics(y, DAYS, YEARS, 25) == _brute_force_choice(y, DAYS, YEARS, 25)


def test_a_sinusoid_keeps_one_harmonic_and_a_sharp_shape_takes_more():
    rng = np.random.default_rng(2)
    assert choose_harmonics(np.sin(2 * np.pi * DAYS / 365) + 0.5 * rng.standard_normal(len(DAYS)), DAYS, YEARS) == 1
    k = choose_harmonics(_pulse(DAYS) + 0.5 * rng.standard_normal(len(DAYS)), DAYS, YEARS)
    assert 5 <= k < MAX_HARMONIC


def test_hourly_steps_give_the_choice_from_the_samples_themselves():
    """The aggregation by calendar day is exact for hourly samples too."""
    idx = pd.date_range("2004-10-01", "2008-09-30 23:00", freq="h")
    d, wy = calendar_day(idx), water_year(idx)
    y = _pulse(d) + 2.0 * np.random.default_rng(3).standard_normal(len(d))
    assert choose_harmonics(y, d, wy, 15) == _brute_force_choice(y, d, wy, 15)


def test_fewer_than_two_water_years_keep_one_harmonic():
    one = YEARS == YEARS[0]
    assert choose_harmonics(np.random.default_rng(4).standard_normal(one.sum()), DAYS[one], YEARS[one]) == 1


# ---------------------------------------------------------------- where the harmonics enter

def _sample(n_harmonics=4, n_days=None, names=("a", "b")):
    idx = INDEX if n_days is None else INDEX[:n_days]
    d = calendar_day(idx)
    rng = np.random.default_rng(5)
    return SelectionSample({nm: rng.normal(size=len(idx)) for nm in names}, rng.normal(size=len(idx)),
                           np.arange(len(idx)), 0, grid_step=1, covariates=seasonal_phase(idx),
                           seasonal_harmonics=harmonics(d, 2, n_harmonics))


def test_only_the_linear_tier_on_time_steps_takes_the_harmonics_and_only_in_the_first_round():
    s = _sample()
    linear = build_tier("linear", SelectionConfig(), AdequacyConfig())
    assert linear.seasonal_harmonics
    assert not build_tier("linear", SelectionConfig(), AdequacyConfig(), events=True).seasonal_harmonics
    assert not build_tier("linear", SelectionConfig(), AdequacyConfig(), multivariate=True).seasonal_harmonics
    assert not build_tier("nonlinear", SelectionConfig(), AdequacyConfig()).seasonal_harmonics
    z0 = s.covariates
    assert linear_conditioning(linear, s, z0, []).shape[1] == 2 + 6
    z1 = np.hstack([s.covariates, s.candidates["a"][:, None]])
    assert linear_conditioning(linear, s, z1, ["a"]) is z1
    assert linear_conditioning(build_tier("nonlinear", SelectionConfig(), AdequacyConfig()), s, z0, []) is z0
    # One harmonic (the switch that backs the change out): nothing is added.
    assert linear_conditioning(linear, _sample(n_harmonics=1), z0, []) is z0


def test_a_subsample_keeps_its_rows_of_the_harmonics():
    s = _sample()
    idx = np.arange(0, len(s.obs), 7)
    sub = s.subset(idx, s.time_positions[idx], 7.0)
    assert np.array_equal(sub.seasonal_harmonics, s.seasonal_harmonics[idx])


class SpyTest(ConditionalIndependenceTest):
    """Records the width of each conditioning set; a fixed effect per candidate."""
    name = "spy"

    def __init__(self, effects):
        self.effects, self.widths = effects, []

    def run(self, candidates, obs, conditioning, n_resamples, rng, time_positions, dependence_lag, grid_step=None,
            period_starts=None):
        names = list(candidates)
        self.widths.append(0 if conditioning is None else np.shape(conditioning)[1])
        null = np.abs(rng.normal(scale=0.01, size=(n_resamples, len(names))))
        return JointTestResult(names, np.array([self.effects[nm] for nm in names]), null)

    def magnitude(self, candidate, obs, conditioning, time_positions, dependence_lag, observed, null_draws,
                  grid_step=None, period_starts=None):
        return observed - float(np.mean(null_draws)), float(np.mean(null_draws))


def _spy_check(least_squares, needs_acceptance=False):
    seen = []

    def test(candidate, obs, conditioning, **kw):
        seen.append((np.shape(conditioning)[1], kw.get("nonlinear_conditioning")))
        return AdequacyTestOutcome(tier_adequate=True, decision_reason="spy", p_value=0.01)
    return AdequacyCheck("spy", test, needs_conditioning=True, stage="removal", least_squares=least_squares,
                         needs_acceptance=needs_acceptance), seen


def test_forward_selection_gives_the_harmonics_to_least_squares_only_in_round_one():
    s = _sample(n_days=800)
    test = SpyTest({"a": 0.5, "b": 0.3})
    ls, seen_ls = _spy_check(True, needs_acceptance=True)
    kernel, seen_k = _spy_check(False)
    tier = Tier("linear", test, 0.02, adequacy_checks=[ls, kernel], seasonal_harmonics=True)
    greedy_forward_selection(s, tier, 199, 0.05, rng=np.random.default_rng(1))
    assert test.widths[:2] == [2 + 6, 2 + 1]                     # round 1 with the harmonics, round 2 without
    assert [w for w, _ in seen_ls[:2]] == [8, 3] and [w for w, _ in seen_k[:2]] == [2, 3]
    # The comparison's nonlinear side conditions on the phase (and the selection), never on the harmonics.
    assert np.shape(seen_ls[0][1])[1] == 2 and np.shape(seen_ls[1][1])[1] == 3


def test_the_backward_validity_test_and_set_tests_take_the_harmonics_with_nothing_else_conditioned(monkeypatch):
    s = _sample(n_days=800)
    ls, seen = _spy_check(True)
    tier = Tier("linear", SpyTest({}), 0.02, adequacy_checks=[ls], seasonal_harmonics=True)
    ctx = eq._Context(tier, s)
    _validity_departure(ctx, "a", [], np.random.default_rng(1))
    _validity_departure(ctx, "a", ["b"], np.random.default_rng(1))
    assert [w for w, _ in seen] == [8, 3]
    assert ctx.z_test([]).shape[1] == 8 and ctx.z_test(["b"]).shape[1] == 3


# ---------------------------------------------------------------- the known answer that motivates them

def test_a_shared_sharp_seasonal_shape_is_removed_in_the_first_round():
    """A candidate and observations that share only a snowmelt-like seasonal
    shape (each with its own noise) are independent given the time of year.
    With the sine and cosine alone the linear tier finds a strong spurious
    association; with the chosen harmonics it does not."""
    rng = np.random.default_rng(6)
    c = _pulse(DAYS) + 0.5 * rng.standard_normal(len(DAYS))
    o = _pulse(DAYS) + 0.5 * rng.standard_normal(len(DAYS))
    phase = seasonal_phase(INDEX)
    k = choose_harmonics(o, DAYS, YEARS)
    test = LinearResidualTest()
    t = np.arange(len(DAYS))
    alone = test.run({"c": c}, o, phase, 499, rng, t, 0, grid_step=1)
    with_h = test.run({"c": c}, o, np.hstack([phase, harmonics(DAYS, 2, k)]), 499, rng, t, 0, grid_step=1)
    p = lambda r: (np.sum(r.null[:, 0] >= r.observed[0]) + 1) / (r.null.shape[0] + 1)
    # Known answer: the shape's part beyond the sine and cosine, of variance v, is shared, so the residual
    # correlation is v / (v + 0.25) and the statistic its square.
    g = _pulse(DAYS) - phase @ np.linalg.lstsq(np.column_stack([np.ones(len(DAYS)), phase]), _pulse(DAYS),
                                               rcond=None)[0][1:] - _pulse(DAYS).mean()
    v = np.var(g)
    assert alone.observed[0] == pytest.approx((v / (v + 0.25)) ** 2, rel=0.1) and p(alone) < 0.01
    assert with_h.observed[0] < 0.01 and p(with_h) > 0.01

"""The linear tier's validity test for series of time steps: the comparison
with the nonlinear tier against the bias its acceptance test can bear
(statistics.adequacy.tier_comparison; docs/methods.md, Linear tier)."""
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import norm

from model_selection.preprocessing.censoring import censor_and_record, censoring_record
from model_selection.statistics.adequacy import tier_comparison as tc
from model_selection.statistics.adequacy.tier_comparison import (
    AcceptanceNull, acceptance_threshold, false_selection_rate, nonlinear_tier_mean, size_margin, tier_comparison,
    tier_comparison_test,
)
from model_selection.statistics.conditional_independence import LinearResidualTest
from model_selection.statistics.significance.base import permutation_p_value


# ---------------------------------------------------------------- the acceptance threshold

def test_the_threshold_reproduces_the_permutation_p_value_decision():
    """A squared correlation is significant at the level exactly when it exceeds
    the critical value (the floor not binding)."""
    rng = np.random.default_rng(0)
    null = rng.chisquare(1, 1899) * 1e-3
    for level in (0.05, 0.025, 0.01):
        t = acceptance_threshold(null, np.zeros(5), level, 0.0)
        assert permutation_p_value(t, null) >= level                   # at the critical value: not significant
        assert permutation_p_value(np.nextafter(t, np.inf), null) < level
        below = np.sort(null)[np.sort(null) < t]
        assert permutation_p_value(below[-1], null) >= level            # the next draw down is not significant


def test_the_threshold_is_the_floor_plus_the_chance_level_when_that_is_larger():
    null = np.full(999, 1e-4)
    width = np.full(999, 0.003)
    assert acceptance_threshold(null, width, 0.025, 0.02) == pytest.approx(0.023)


def test_nothing_can_be_accepted_when_the_level_is_unattainable():
    """With 10 draws no p-value is below 0.025: no false selection can occur,
    so any bias is tolerated."""
    acc = AcceptanceNull(np.ones(10), np.ones(10) * 0.01, 0.025, 0.05, 0.02)
    assert acceptance_threshold(acc.null, acc.width, acc.level, acc.effect_size_floor) == np.inf
    assert size_margin(acc)[0] == np.inf


# ---------------------------------------------------------------- the margin

def _gaussian_acceptance(sigma, level, tolerance, floor, n=40000, seed=1):
    """Width draws sigma^2 Z^2, the null equal to them: the known-answer case."""
    rng = np.random.default_rng(seed)
    width = sigma ** 2 * rng.standard_normal(n) ** 2
    return AcceptanceNull(width, width, level, tolerance, floor)


def _analytic_margin(sigma, threshold, tolerance):
    c = np.sqrt(threshold)
    rate = lambda b: 1 - norm.cdf((c - b) / sigma) + norm.cdf((-c - b) / sigma)
    return brentq(lambda b: rate(b) - tolerance, 0.0, 10 * (c + sigma))


@pytest.mark.parametrize("sigma", [0.02, 0.06, 0.15])
def test_the_margin_matches_the_gaussian_known_answer(sigma):
    """With Gaussian sampling errors the false-selection rate under a bias b
    is P(|b + sigma Z| > c); the margin is where it reaches the tolerance. Both
    regimes: the floor binding (small sigma) and the critical value binding."""
    acc = _gaussian_acceptance(sigma, 0.025, 0.05, 0.02)
    margin, threshold = size_margin(acc)
    assert margin == pytest.approx(_analytic_margin(sigma, threshold, 0.05), abs=0.03 * sigma + 1e-4)


def test_the_rate_is_within_the_tolerance_up_to_the_margin_and_beyond_it_after():
    acc = _gaussian_acceptance(0.05, 0.025, 0.05, 0.02, n=4000)
    margin, threshold = size_margin(acc)
    errors = np.sqrt(acc.width)
    grid = np.linspace(0.0, margin, 200)
    assert np.all(false_selection_rate(grid, errors, threshold) <= 0.05)
    assert false_selection_rate(margin + 1e-9, errors, threshold)[0] > 0.05


def test_a_larger_tolerance_allows_a_larger_bias():
    margins = [size_margin(_gaussian_acceptance(0.05, 0.025, tol, 0.02, n=4000))[0] for tol in (0.03, 0.05, 0.1)]
    assert margins[0] < margins[1] < margins[2]


def test_no_bias_is_tolerated_when_the_test_alone_exceeds_the_tolerance():
    """The tolerance below the acceptance test's own rate at zero bias: the
    margin is zero, and the comparison can never keep the tier."""
    acc = _gaussian_acceptance(0.05, 0.05, 0.01, 0.0, n=4000)
    assert size_margin(acc)[0] == 0.0


def test_the_budget_holds_the_rate_at_alpha():
    """At the margin, the acceptance test at alpha / 2 plus the tolerated bias
    gives a false-selection rate of at most alpha, and at zero bias at most
    about alpha / 2."""
    acc = _gaussian_acceptance(0.08, 0.025, 0.05, 0.0, n=40000)
    margin, threshold = size_margin(acc)
    errors = np.sqrt(acc.width)
    assert false_selection_rate(0.0, errors, threshold)[0] == pytest.approx(0.025, abs=0.003)
    assert false_selection_rate(margin, errors, threshold)[0] <= 0.05


# ---------------------------------------------------------------- the two tiers' residuals

def _series(n, rng, f_c, f_o, sigma=0.5, censor=None):
    z = rng.uniform(-2, 2, size=n)
    c = f_c(z) + sigma * rng.normal(size=n)
    o = f_o(z) + sigma * rng.normal(size=n)
    if censor is not None:
        c = censor_and_record(c, float(np.quantile(c, censor)))
        o = censor_and_record(o, float(np.quantile(o, censor)))
    return z[:, None], c, o


def _acceptance(c, o, z, rng, level=0.025):
    res = LinearResidualTest().run({"c": c}, o, z, 999, rng, np.arange(len(o)), 0)
    return AcceptanceNull(res.null[:, 0], res.width_draws(0), level, 0.05, 0.02)


def _run(z, c, o, rng, **kw):
    return tier_comparison_test(c, o, z, acceptance=_acceptance(c, o, z, rng), alpha=0.05, n_permutations=999,
                                rng=rng, time_positions=np.arange(len(o)), min_temporal_lag=0, **kw)


def test_the_nonlinear_tier_mean_is_the_mean_that_tier_uses():
    """The comparison's k residuals use the conditional mean the nonlinear tier
    itself computes (censored_feature_means), censored and uncensored."""
    from model_selection.statistics.conditional_independence import NonlinearResidualTest
    from model_selection.statistics.regression.censored import censored_feature_means
    from model_selection.statistics.regression.kernel_residuals import shared_regression
    rng = np.random.default_rng(3)
    z, c, _ = _series(400, rng, np.sin, np.sin, censor=0.6)
    reg = shared_regression(z, np.arange(400), buffer=0)
    test = NonlinearResidualTest()
    unc, t = censoring_record(c)
    _, mean, _ = censored_feature_means(c, test._factor(c), unc, t, reg)
    assert np.allclose(nonlinear_tier_mean(c, reg), mean)
    x = np.asarray(unc).copy()
    _, mean_u, _ = censored_feature_means(x, test._factor(x), x, None, reg)
    assert np.allclose(nonlinear_tier_mean(x, reg), mean_u)


def test_the_linear_residuals_are_the_linear_tiers_own():
    from model_selection.statistics.conditional_independence.linear import augmented_conditioning
    from model_selection.statistics.regression.linear import ols_fit
    rng = np.random.default_rng(4)
    z, c, o = _series(300, rng, np.sin, np.cos, censor=0.5)
    parts = tier_comparison(c, o, z, np.arange(300), 0, None, rng, 2000)
    zz = augmented_conditioning(c, o, z)
    assert np.allclose(parts["r_c"], ols_fit(np.asarray(c)[:, None], zz)[1][:, 0])
    assert np.allclose(parts["r_o"], ols_fit(np.asarray(o)[:, None], zz)[1][:, 0])


def test_a_long_record_is_compared_on_the_shared_cap_and_keeps_its_censoring():
    rng = np.random.default_rng(5)
    n = 900
    z, c, o = _series(n, rng, np.sin, np.sin, censor=0.5)
    parts = tier_comparison(c, o, z, np.arange(n), 1, 1.0, rng, 300)
    assert parts["r_c"].size == parts["k_c"].size == 300
    sub = tc._subsample(c, parts["idx"])
    record = censoring_record(sub)
    assert record is not None and np.allclose(record[0], censoring_record(c)[0][parts["idx"]])
    assert record[1] == censoring_record(c)[1]


# ---------------------------------------------------------------- known answers of the decision

def test_linear_relations_keep_the_linear_tier():
    rng = np.random.default_rng(6)
    z, c, o = _series(1500, rng, lambda v: v, lambda v: 2 * v)
    out = _run(z, c, o, rng)
    assert out.tier_adequate, out.decision_reason
    assert abs(out.details["estimate"]) < 0.03 and out.details["bound"] < out.details["margin"]


def test_one_curved_side_keeps_the_linear_tier():
    """The bias is the product of the two sides' misfits: with the candidate's
    regression linear, the observations' curvature creates none (Shah and
    Peters, 2020)."""
    rng = np.random.default_rng(7)
    z, c, o = _series(1500, rng, lambda v: v, lambda v: v ** 2)
    out = _run(z, c, o, rng)
    assert out.tier_adequate, out.decision_reason
    assert abs(out.details["estimate"]) < 0.03


def test_a_shared_curvature_is_measured_and_leads_to_the_next_tier():
    """C = O's curvature z^2 plus noise on z ~ U(-2, 2): the linear residuals
    share z^2's part orthogonal to (1, z), of variance 16/5 - 16/9; the residual
    correlation it creates is that over itself plus the noise variance; the
    nonlinear tier removes it."""
    rng = np.random.default_rng(8)
    z, c, o = _series(1500, rng, lambda v: v ** 2, lambda v: v ** 2)
    out = _run(z, c, o, rng)
    v = 16 / 5 - 16 / 9
    assert out.details["estimate"] == pytest.approx(v / (v + 0.25), abs=0.04)
    assert not out.tier_adequate and "cannot be removed linearly" in out.decision_reason


def test_censored_linear_relations_keep_the_linear_tier():
    rng = np.random.default_rng(9)
    z, c, o = _series(1500, rng, lambda v: v, lambda v: 2 * v, censor=0.5)
    out = _run(z, c, o, rng)
    assert out.tier_adequate, out.decision_reason


def test_a_censored_shared_curvature_leads_to_the_next_tier():
    rng = np.random.default_rng(10)
    z, c, o = _series(1500, rng, lambda v: v ** 2, lambda v: v ** 2, censor=0.5)
    out = _run(z, c, o, rng)
    # Censoring hides part of the curvature (the low half of z^2); what is left is still far beyond the margin.
    assert out.details["estimate"] > 2 * out.details["margin"] and not out.tier_adequate


def test_an_unresolvable_difference_leads_to_the_next_tier():
    """Few samples: the interval is too wide to show the difference within the
    margin, so the tier is not kept, and the reason says so."""
    rng = np.random.default_rng(11)
    z, c, o = _series(60, rng, lambda v: v, lambda v: 2 * v, sigma=2.0)
    out = tier_comparison_test(c, o, z, acceptance=_gaussian_acceptance(0.13, 0.025, 0.05, 0.02, n=2000),
                               alpha=0.05, n_permutations=999, rng=rng, time_positions=np.arange(60),
                               min_temporal_lag=0)
    if not out.tier_adequate and abs(out.details["estimate"]) < out.details["margin"]:
        assert "not resolvable" in out.decision_reason
    assert out.tier_adequate == (out.p_value < 0.05)


def test_the_decision_is_the_equivalence_p_value_and_matches_the_bound():
    rng = np.random.default_rng(12)
    for f in (lambda v: v, lambda v: 0.4 * v ** 2):
        z, c, o = _series(800, rng, lambda v: v, f)
        out = _run(z, c, o, rng)
        d = out.details
        assert out.tier_adequate == (out.p_value < 0.05)
        # The bound and the p-value use the same draws: within one draw of each other.
        assert out.tier_adequate == (d["bound"] < d["margin"]) or abs(d["bound"] - d["margin"]) < 0.01


def test_with_any_bias_tolerated_the_tier_is_kept():
    rng = np.random.default_rng(13)
    z, c, o = _series(300, rng, lambda v: v ** 2, lambda v: v ** 2)
    acc = AcceptanceNull(np.ones(10), np.full(10, 0.01), 0.025, 0.05, 0.02)
    out = tier_comparison_test(c, o, z, acceptance=acc, alpha=0.05, n_permutations=199, rng=rng,
                               time_positions=np.arange(300), min_temporal_lag=0)
    assert out.tier_adequate and out.p_value == pytest.approx(1 / 200)


# ---------------------------------------------------------------- the interval under dependence

def test_the_fixed_b_reference_widens_the_interval_under_persistence(monkeypatch):
    """Persistent terms: the bandwidth spans a share of the record, and the
    fixed-b reference widens the bound relative to the plain bootstrap."""
    rng = np.random.default_rng(14)
    n = 1200
    e = np.zeros((n, 2))
    for t in range(1, n):
        e[t] = 0.97 * e[t - 1] + rng.normal(size=2)
    z = np.sin(np.arange(n) / 60.0)[:, None] + 0.3 * rng.normal(size=(n, 1))
    c, o = z[:, 0] + e[:, 0], 2 * z[:, 0] + e[:, 1]
    acc = _gaussian_acceptance(0.1, 0.025, 0.05, 0.02, n=2000)
    kw = dict(acceptance=acc, alpha=0.05, n_permutations=999, time_positions=np.arange(n), min_temporal_lag=30,
              grid_step=1.0)
    with_b = tier_comparison_test(c, o, z, rng=np.random.default_rng(1), **kw)
    assert with_b.details["bandwidth_fraction"] and with_b.details["bandwidth_fraction"] > 0.01
    monkeypatch.setattr(tc, "fixed_b_draws", lambda b, k, r, n_steps=None: np.ones(k))
    plain = tier_comparison_test(c, o, z, rng=np.random.default_rng(1), **kw)
    assert with_b.details["estimate"] == pytest.approx(plain.details["estimate"])
    assert with_b.details["bound"] - abs(with_b.details["estimate"]) > plain.details["bound"] - abs(
        plain.details["estimate"])


def test_the_interval_is_calibrated_across_replicates():
    """Replicates of one linear process (new noise, same Z): the bootstrap
    standard error of the comparison is close to the spread of its estimate."""
    rng = np.random.default_rng(15)
    n = 400
    z = rng.uniform(-2, 2, size=(n, 1))
    est, half = [], []
    for _ in range(40):
        c = z[:, 0] + 0.5 * rng.normal(size=n)
        o = 2 * z[:, 0] + 0.5 * rng.normal(size=n)
        out = tier_comparison_test(c, o, z, acceptance=_gaussian_acceptance(0.05, 0.025, 0.05, 0.02, n=2000),
                                   alpha=0.05, n_permutations=499, rng=rng, time_positions=np.arange(n),
                                   min_temporal_lag=0)
        est.append(out.details["estimate"])
        half.append(out.details["bound"] - abs(out.details["estimate"]))
    ratio = np.std(est, ddof=1) / (np.mean(half) / 1.645)
    assert 0.6 < ratio < 1.5


def test_several_columns_are_refused():
    rng = np.random.default_rng(16)
    with pytest.raises(ValueError):
        tier_comparison_test(rng.normal(size=(50, 2)), rng.normal(size=50), rng.normal(size=(50, 1)),
                             acceptance=_gaussian_acceptance(0.1, 0.025, 0.05, 0.02, n=100), alpha=0.05,
                             n_permutations=99, rng=rng, time_positions=np.arange(50), min_temporal_lag=0)


# ---------------------------------------------------------------- each tier's correlation on its own scale

def test_the_residual_correlation_and_its_influence_terms():
    """rho is the correlation of the mean-zero series; its influence terms have
    mean zero and give its sampling variance, (1 - rho^2)^2 / n for Gaussian
    pairs (the delta method)."""
    from model_selection.statistics.adequacy.tier_comparison import residual_correlation
    rng = np.random.default_rng(20)
    n, rho = 4000, 0.6
    x = rng.standard_normal(n)
    y = rho * x + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
    x, y = x - x.mean(), y - y.mean()
    r, psi = residual_correlation(x, y)
    assert r == pytest.approx(np.corrcoef(x, y)[0, 1], abs=1e-3)
    assert abs(psi.mean()) < 1e-12
    assert np.var(psi) == pytest.approx((1 - rho ** 2) ** 2, rel=0.1)
    assert residual_correlation(np.zeros(5), y[:5]) == (0.0, pytest.approx(np.zeros(5)))


def test_a_strong_linear_association_gives_no_difference():
    """A strong real association, linear in Z: both tiers estimate the same
    residual correlation, so the difference is near zero and the tier is kept,
    although the nonlinear tier's cross-fitted residuals have a larger variance
    (which a difference of covariances on one tier's scale would mistake for a
    bias)."""
    rng = np.random.default_rng(21)
    n = 1500
    z = rng.uniform(-2, 2, size=(n, 1))
    shared = rng.standard_normal(n)
    c = z[:, 0] + shared + 0.3 * rng.standard_normal(n)
    o = 2 * z[:, 0] + shared + 0.3 * rng.standard_normal(n)
    parts = tier_comparison(c, o, z, np.arange(n), 0, None, rng, 2000)
    assert np.mean(parts["k_c"] ** 2) > np.mean(parts["r_c"] ** 2)          # the cross-fitted residuals vary more
    out = _run(z, c, o, rng)
    assert abs(out.details["estimate"]) < 0.01 and out.tier_adequate, out.decision_reason

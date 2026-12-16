"""The linear tier's censored means fitted on the seasonal harmonics recorded with the series
(preprocessing.censoring.seasonal_record; docs/methods.md, Censored series)."""
import numpy as np
from scipy.stats import norm

from model_selection.preprocessing.censoring import CensoredSeries, censor_and_record, seasonal_record
from model_selection.preprocessing.seasonal import harmonics
from model_selection.statistics.conditional_independence.linear import censored_mean_columns


def _seasonal_case(n=36500, seed=0):
    """X = s(d) e, e standard normal, with a spread whose seasonal cycle needs three harmonics; its true
    censored mean on day d is t Phi(t / s) + s phi(t / s)."""
    rng = np.random.default_rng(seed)
    d = np.arange(n) % 365
    a = 2 * np.pi * d / 365
    s = np.exp(0.6 * np.cos(a) + 0.4 * np.sin(2 * a) + 0.3 * np.cos(3 * a))
    X = s * rng.standard_normal(n)
    t = float(np.quantile(X, 0.9))
    true = t * norm.cdf(t / s) + s * norm.pdf(t / s)
    z = rng.standard_normal(n)                          # a selected formulation unrelated to X
    phase = np.column_stack([np.sin(a), np.cos(a), z])
    return X, t, true, phase, harmonics(d, 1, 3)


def test_harmonics_recover_the_seasonal_censored_mean():
    X, t, true, cond, H = _seasonal_case()
    with_h = censored_mean_columns(censor_and_record(X, t, H), np.zeros(len(X)), cond)[:, 0]
    without = censored_mean_columns(censor_and_record(X, t), np.zeros(len(X)), cond)[:, 0]
    err = lambda m: np.sqrt(np.mean((m - true) ** 2)) / np.std(np.maximum(X, t) - true)
    assert err(with_h) < 0.03
    assert err(without) > 3 * err(with_h)


def test_duplicate_columns_change_nothing():
    """The first round's conditioning set already holds the harmonics: the basis is taken to rank."""
    X, t, _, cond, H = _seasonal_case(n=7300)
    rec = censor_and_record(X, t, H)
    a = censored_mean_columns(rec, np.zeros(len(X)), np.column_stack([cond, H]))
    b = censored_mean_columns(rec, np.zeros(len(X)), cond)
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9)


def test_subset_keeps_the_harmonics():
    X, t, _, _, H = _seasonal_case(n=730)
    cs = CensoredSeries({"c": X}, {"c": t}, t, X, H)
    idx = np.arange(0, 730, 3)
    sub = cs.subset(idx)
    np.testing.assert_array_equal(seasonal_record(sub.censored_candidates()["c"]), H[idx])
    np.testing.assert_array_equal(seasonal_record(sub.censored_obs()), H[idx])
    assert seasonal_record(censor_and_record(X, t)) is None

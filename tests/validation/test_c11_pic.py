"""Partial informational correlation (validation.c11.pic): the published estimator's known answers (Sharma, 2000;
Sharma and Mehrotra, 2014). The checks compare with values fixed by definition, not with the estimator's own
approximations: the kernel density against a direct sum, the bandwidth against Sharma (2000), Eq. 6, and the
dependence measures against the properties the authors state."""
import numpy as np

from validation.c11 import pic as P


def test_the_density_is_the_gaussian_kernel_estimate_of_sharma_2000():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(50, 3)) @ np.array([[1, 0.5, 0], [0, 1, 0.3], [0, 0, 1]])
    s = np.cov(v, rowvar=False)
    si, lam = np.linalg.inv(s), (4 / 5) ** (1 / 7) * 50 ** (-1 / 7)
    direct = np.array([np.mean([np.exp(-(a - b) @ si @ (a - b) / (2 * lam ** 2)) for j, b in enumerate(v) if j != i])
                       for i, a in enumerate(v)])                 # each sample left out
    direct /= (2 * np.pi) ** 1.5 * lam ** 3 * np.sqrt(np.linalg.det(s))
    assert abs(P.bandwidth(50, 3) - lam) < 1e-15
    assert np.max(np.abs(P.log_density(v) - np.log(direct))) < 1e-10


def test_a_sample_far_from_the_others_has_a_finite_density():
    rng = np.random.default_rng(6)
    v = np.r_[rng.normal(size=300), 60.0]                     # every kernel term of the last sample underflows
    out = P.log_density(v)
    lam, s = P.bandwidth(301, 1), np.std(v, ddof=1)
    d2 = ((60.0 - v[:-1]) / s) ** 2
    m = d2.min()
    expect = -m / (2 * lam ** 2) + np.log(np.sum(np.exp(-(d2 - m) / (2 * lam ** 2)))) - np.log(300) \
        - 0.5 * np.log(2 * np.pi) - np.log(lam) - np.log(s)
    assert np.all(np.isfinite(out)) and abs(out[-1] - expect) < 1e-9


def test_the_authors_ar1_case_is_reproduced():
    """Sharma and Mehrotra (2014), Table 2: AR1, x_t = 0.9 x_(t-1) + 0.866 e_t, 500 values; lag 2 given lag 1 is
    selected in 3% of samples by their critical value at the 10% level."""
    from scipy import stats
    hits = []
    for r in range(15):
        rng = np.random.default_rng(r)
        e, x = rng.normal(size=520), np.zeros(520)
        for t in range(1, 520):
            x[t] = 0.9 * x[t - 1] + 0.866 * e[t]
        x = x[20:]
        y, lag1, lag2 = x[2:], x[1:-1], x[:-2]
        n = y.size
        t = stats.t.ppf(0.9, n - 1)
        hits.append(P.pic(P._Step(y, lag1[:, None]).pi(lag2)) > np.sqrt(t * t / (t * t + n - 1)))
    assert sum(hits) <= 3


def test_informational_correlation_approaches_the_correlation_of_gaussian_data():
    rng = np.random.default_rng(1)
    x = rng.normal(size=3000)
    p = 0.6 * x + 0.8 * rng.normal(size=3000)
    ic = P.pic(P._Step(x, None).pi(p))
    assert abs(ic - abs(np.corrcoef(x, p)[0, 1])) < 0.05


def test_a_candidate_predictable_from_the_selected_set_adds_nothing():
    rng = np.random.default_rng(2)
    z = rng.normal(size=(400, 2))
    x = z.sum(axis=1) + rng.normal(size=400)
    assert P._Step(x, z).pi(z.mean(axis=1)) is None         # an exact linear function: a singular set, not eligible
    parts = {"a": z[:, 0], "b": z[:, 1]}
    sel, trace = P.stepwise(x, {**parts, "mean": z.mean(axis=1)}, np.random.default_rng(0), n_shuffles=20)
    assert "mean" not in sel or len(sel) < 3                  # never added once both parts are selected
    assert all(t["best"] != "mean" for t in trace[2:])


def test_a_rearranged_candidate_is_the_null_and_the_stepwise_rule_stops_at_the_first_insignificant_step():
    rng = np.random.default_rng(3)
    n = 600
    a, b = rng.normal(size=n), rng.normal(size=n)
    x = a + 0.7 * b + 0.5 * rng.normal(size=n)
    sel, trace = P.stepwise(x, {"a": a, "b": b, "n1": rng.normal(size=n), "n2": rng.normal(size=n)},
                            np.random.default_rng(4), n_shuffles=40)
    assert sel[:2] == ["a", "b"] and trace[-1]["added"] is False and len(trace) == len(sel) + 1
    assert all(t["pi"] > t["threshold"] for t in trace[:-1]) and trace[-1]["pi"] <= trace[-1]["threshold"]


def test_the_rearrangements_are_reproducible_from_the_seed():
    rng = np.random.default_rng(5)
    x, p, q = rng.normal(size=(3, 300))
    one = P.stepwise(x + p, {"p": p, "q": q}, np.random.default_rng(9), n_shuffles=20)
    two = P.stepwise(x + p, {"p": p, "q": q}, np.random.default_rng(9), n_shuffles=20)
    assert one == two


def test_the_c_and_numpy_kernel_sums_agree():
    import pytest
    if P._lib() is None:
        pytest.skip("no C compiler here: the numpy sums are the ones in use")
    rng = np.random.default_rng(11)
    u = rng.normal(size=(700, 3))
    u[-1] = 40.0                                                 # a sample whose terms all underflow
    lam = P.bandwidth(700, 3)
    import ctypes
    lib, out = P._lib(), np.empty(700)
    lib.kernel_sums(u.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 700, 3, lam,
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    c = np.log(out[:-1])
    assert np.max(np.abs(c - P._numpy_log_sums(u, lam)[:-1])) < 1e-9
    last = lib.row_log_sum(u.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 700, 3, lam, 699)
    assert abs(last - P._numpy_log_sums(u, lam)[-1]) < 1e-9


def test_given_predictors_stay_in_z_and_a_candidate_carrying_only_them_is_not_selected():
    """Predictors identified beforehand (Sharma and Mehrotra, 2014, paragraph 10) are never selected. A candidate
    that depends on the response only through them adds nothing given them: without them it is selected, with
    them it is not, and a candidate with its own information still is."""
    rng = np.random.default_rng(3)
    n = 400
    phase = np.column_stack([np.sin(2 * np.pi * np.arange(n) / 50), np.cos(2 * np.pi * np.arange(n) / 50)])
    s, w = phase[:, 0], rng.normal(size=n)
    x = s + w + 0.3 * rng.normal(size=n)
    seasonal = s + 0.3 * rng.normal(size=n)          # carries only the season
    own = w + 0.3 * rng.normal(size=n)               # carries information the season does not
    without, _ = P.stepwise(x, {"seasonal": seasonal}, np.random.default_rng(1))
    given, trace = P.stepwise(x, {"seasonal": seasonal, "own": own}, np.random.default_rng(1), given=phase)
    assert without == ["seasonal"]
    assert given == ["own"] and trace[-1]["best"] == "seasonal" and not trace[-1]["added"]

"""The confidence bound that divides formulations not selected into ruled out
and not resolvable (selection.resolution; docs/methods.md, Interchangeable
formulations, Classes and Confidence bound in the linear tier)."""
import numpy as np
import pytest

from model_selection.selection import SelectionConfig, SelectionSample
from model_selection.selection.config import AdequacyConfig
from model_selection.selection.resolution import bounds_apply, contribution_bounds
from model_selection.selection.stage import run_selection_stage
from model_selection.selection.tiers import build_tier
from model_selection.statistics.conditional_independence.linear import LinearResidualTest

FLOOR = 0.02


def _bounds(cands, obs, z=None, seed=0, n_resamples=399, alpha=0.05, positions=None, lag=1.0):
    n = len(obs)
    return contribution_bounds(cands, obs, z, floor=FLOOR, alpha=alpha, n_resamples=n_resamples,
                               rng=np.random.default_rng(seed),
                               time_positions=np.arange(n) if positions is None else positions,
                               dependence_lag=lag)


def _with_rho2(rng, n, rho2, z=None):
    """A candidate whose residual correlation with obs, given z, is sqrt(rho2) in the population."""
    obs = rng.normal(size=n) + (0.0 if z is None else z @ np.ones(z.shape[1]))
    e = rng.normal(size=n)
    r = np.sqrt(rho2)
    o_res = obs - (0.0 if z is None else z @ np.ones(z.shape[1]))
    cand = r * o_res + np.sqrt(1 - rho2) * e + (0.0 if z is None else 2.0 * z[:, 0])
    return cand, obs


def test_a_null_candidate_on_a_long_record_is_ruled_out():
    rng = np.random.default_rng(1)
    n = 6000
    obs = rng.normal(size=n)
    out = _bounds({"null": rng.normal(size=n)}, obs)
    b = out["bounds"]["null"]
    assert b["ruled_out"] and b["upper_bound"] < FLOOR and b["upper_bound"] >= b["rho2"]


def test_a_contribution_well_above_the_floor_is_not_ruled_out():
    rng = np.random.default_rng(2)
    cand, obs = _with_rho2(rng, 4000, 0.10)
    b = _bounds({"c": cand}, obs)["bounds"]["c"]
    assert not b["ruled_out"] and b["upper_bound"] > 0.10 > FLOOR


def test_a_short_record_cannot_rule_out_even_a_null():
    """With few samples, the bound reaches the floor: not resolvable."""
    rng = np.random.default_rng(3)
    obs = rng.normal(size=60)
    b = _bounds({"null": rng.normal(size=60)}, obs)["bounds"]["null"]
    assert not b["ruled_out"] and b["upper_bound"] >= FLOOR


def test_the_bound_brackets_the_estimate_and_stays_within_one():
    rng = np.random.default_rng(4)
    cand, obs = _with_rho2(rng, 300, 0.9)
    b = _bounds({"c": cand}, obs)["bounds"]["c"]
    assert b["rho2"] <= b["upper_bound"] <= 1.0


def test_the_estimate_is_the_linear_tests_statistic_given_the_same_conditioning():
    """rho^2 is the quantity the linear tier's acceptance test measures, on its residuals."""
    rng = np.random.default_rng(5)
    n = 800
    z = rng.normal(size=(n, 2))
    cand, obs = _with_rho2(rng, n, 0.05, z)
    b = _bounds({"c": cand}, obs, z)["bounds"]["c"]
    res = LinearResidualTest().run({"c": cand}, obs, z, 19, np.random.default_rng(0), np.arange(n), 1.0)
    assert b["rho2"] == pytest.approx(float(res.observed[0]), rel=1e-10)


def test_the_bound_is_simultaneous_more_candidates_widen_it():
    rng = np.random.default_rng(6)
    n = 1500
    obs = rng.normal(size=n)
    base = rng.normal(size=n)
    one = _bounds({"a": base}, obs, seed=7)
    many = _bounds({"a": base, **{f"x{i}": rng.normal(size=n) for i in range(8)}}, obs, seed=7)
    assert many["critical_value"] > one["critical_value"]
    assert many["bounds"]["a"]["upper_bound"] > one["bounds"]["a"]["upper_bound"]


def test_persistent_residuals_widen_the_bound():
    """Dependence: the same values in a persistent order give a wider bound
    than in a shuffled order, through the test's own bandwidth rule."""
    rng = np.random.default_rng(8)
    n = 3000
    phi = 0.95

    def ar1():
        e = rng.normal(size=n)
        x = np.empty(n)
        x[0] = e[0]
        for t in range(1, n):
            x[t] = phi * x[t - 1] + np.sqrt(1 - phi ** 2) * e[t]
        return x
    c, o = ar1(), ar1()
    persistent = _bounds({"c": c}, o, lag=60)["bounds"]["c"]
    order = rng.permutation(n)
    shuffled = _bounds({"c": c[order]}, o[order], lag=60)["bounds"]["c"]
    assert persistent["upper_bound"] > shuffled["upper_bound"]


def test_a_contribution_at_the_floor_is_ruled_out_at_most_about_alpha():
    """The equivalence test's size: with the true rho^2 at the floor, the
    share ruled out stays near or below alpha (binomial allowance)."""
    rng = np.random.default_rng(9)
    reps, n, ruled = 200, 2000, 0
    for k in range(reps):
        cand, obs = _with_rho2(rng, n, FLOOR)
        ruled += _bounds({"c": cand}, obs, seed=100 + k, n_resamples=199)["bounds"]["c"]["ruled_out"]
    assert ruled / reps <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / reps)


def test_a_candidate_with_several_columns_is_refused():
    rng = np.random.default_rng(10)
    with pytest.raises(ValueError):
        _bounds({"c": rng.normal(size=(100, 2))}, rng.normal(size=100))


def test_no_candidates_gives_no_bounds():
    out = _bounds({}, np.zeros(10))
    assert out["bounds"] == {} and out["critical_value"] is None


def test_the_bound_applies_to_the_linear_tier_on_time_steps_only():
    rng = np.random.default_rng(11)
    n = 50
    scalar = SelectionSample({"a": rng.normal(size=n)}, rng.normal(size=n), np.arange(n), 1)
    cfg = SelectionConfig(measure="linear", n_permutations=19)
    assert bounds_apply(build_tier("linear", cfg), scalar)
    assert not bounds_apply(build_tier("nonlinear", SelectionConfig(measure="nonlinear", n_permutations=19)), scalar)
    vector = SelectionSample({"a": rng.normal(size=(n, 2))}, rng.normal(size=n), np.arange(n), 1)
    assert not bounds_apply(build_tier("linear", cfg), vector)
    events = SelectionSample({"a": rng.normal(size=n)}, rng.normal(size=n), np.arange(n), 1,
                             clusters=np.arange(n) // 5)
    assert not bounds_apply(build_tier("linear", cfg), events)


def _stage(cands, obs, seed=1, measure="linear"):
    n = len(obs)
    sample = SelectionSample(cands, obs, np.arange(n), 1)
    return run_selection_stage(sample, SelectionConfig(measure=measure, n_permutations=199), AdequacyConfig(),
                               False, np.random.default_rng(seed)).selection


def test_a_linear_selection_divides_the_formulations_not_selected():
    """The selected signal; a null ruled out; a weak contribution the record
    cannot resolve. The summary names each class."""
    rng = np.random.default_rng(12)
    n = 3000
    s = rng.normal(size=n)
    weak = rng.normal(size=n)
    obs = s + 0.05 * weak + rng.normal(size=n)
    sel = _stage({"s": s + 0.1 * rng.normal(size=n), "null": rng.normal(size=n), "weak": weak}, obs)
    c = sel.classes
    assert sel.selected == ["s"]
    assert set(c["not_selected"]) == {"null", "weak"}
    assert c["ruled_out"] + c["not_resolvable"] and set(c["ruled_out"]) | set(c["not_resolvable"]) == {"null", "weak"}
    assert "null" in c["ruled_out"]
    assert set(c["bounds"]["bounds"]) == {"null", "weak"}
    assert "Ruled out: " in sel.equivalent_sets_summary


def test_an_empty_selection_is_classed_given_the_season_alone():
    """Nothing selected: every formulation is not selected, and the bound
    divides them given the conditioning set alone."""
    rng = np.random.default_rng(13)
    n = 4000
    obs = rng.normal(size=n)
    sel = _stage({"a": rng.normal(size=n), "b": rng.normal(size=n)}, obs, seed=2)
    assert sel.selected == []
    assert sorted(sel.classes["not_selected"]) == ["a", "b"]
    assert sorted(sel.classes["ruled_out"]) == ["a", "b"]
    assert sel.equivalent_sets_summary.startswith("Nothing selected.") and "Ruled out: a, b." in \
        sel.equivalent_sets_summary


def test_formulations_not_selected_in_the_nonlinear_tier_are_not_divided():
    rng = np.random.default_rng(14)
    n = 400
    s = rng.normal(size=n)
    obs = np.sin(2 * s) + 0.3 * rng.normal(size=n)
    sel = _stage({"s": s, "null": rng.normal(size=n)}, obs, measure="nonlinear")
    c = sel.classes
    assert c["bounds"] is None and not c["ruled_out"] and not c["not_resolvable"]
    if "null" in c["not_selected"]:
        assert "Not selected: null." in sel.equivalent_sets_summary


def test_classes_without_bounds_keep_the_parent_class():
    from model_selection.selection.equivalence import formulation_classes, summarize_sets
    from model_selection.selection.greedy import SelectionResult, SelectionStep
    step = lambda name, acc, p: SelectionStep(formulation=name, association=0.5, p_value=p, accepted=acc,
                                               n_selected_before=0, n_candidates_tested=3, dependence_lag=0)
    sel = SelectionResult(selected=["a"], trajectory=[step("a", True, 0.001), step("b", False, 0.4)])
    sets = [{"set": ["a"], "selected": True, "supported": True, "selected_adds_beyond_set": None, "members": {}}]
    bounds = {"bounds": {"b": {"rho2": 0.001, "upper_bound": 0.01, "ruled_out": True},
                         "c": {"rho2": 0.03, "upper_bound": 0.08, "ruled_out": False}}}
    with_bounds = formulation_classes(sel, [], sets, ["a", "b", "c"], bounds)
    assert with_bounds["ruled_out"] == ["b"] and with_bounds["not_resolvable"] == ["c"]
    line = summarize_sets(sel, [], sets, with_bounds)
    assert "Ruled out: b." in line and "Not resolvable: c." in line and "Not selected:" not in line
    without = formulation_classes(sel, [], sets, ["a", "b", "c"])
    assert without["not_selected"] == ["b", "c"] and not without["ruled_out"] and without["bounds"] is None
    assert "Not selected: b, c." in summarize_sets(sel, [], sets, without)


def test_censored_series_use_the_tests_censored_mean_regressors():
    """Under censoring, the estimate is the test's statistic, with the
    censored means among the regressors (the arrays carry their records)."""
    from model_selection.preprocessing.censoring import censor_and_record
    rng = np.random.default_rng(15)
    n = 1500
    z = rng.normal(size=(n, 1))
    latent_o = z[:, 0] + rng.normal(size=n)
    latent_c = 0.8 * latent_o + 0.6 * rng.normal(size=n)
    t_o, t_c = np.quantile(latent_o, 0.9), np.quantile(latent_c, 0.9)
    obs, cand = censor_and_record(latent_o, t_o), censor_and_record(latent_c, t_c)
    b = _bounds({"c": cand}, obs, z)["bounds"]["c"]
    res = LinearResidualTest().run({"c": cand}, obs, z, 19, np.random.default_rng(0), np.arange(n), 1.0)
    assert b["rho2"] == pytest.approx(float(res.observed[0]), rel=1e-10)
    plain = _bounds({"c": np.asarray(cand, dtype=float).copy()}, np.asarray(obs, dtype=float).copy(), z)
    assert plain["bounds"]["c"]["rho2"] != pytest.approx(b["rho2"], rel=1e-6)

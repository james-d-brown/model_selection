"""A linear-tier finding that a formulation adds, in a comparison or a member
test of a supported set, is checked by the linear adjustment test for its own
conditioning set, and a departure moves the test to the next tier
(selection.equivalence._guarded_adds)."""
import numpy as np

from model_selection.selection import SelectionSample, Tier
from model_selection.selection.equivalence import equally_supported_sets, information_equivalence
from model_selection.selection.greedy import SelectionResult, SelectionStep
from model_selection.selection.tiers import AdequacyCheck
from model_selection.statistics.adequacy.base import AdequacyTestOutcome
from tests.selection.test_greedy import StubTest


def _check(adequate: bool, calls: list):
    def test(candidate, obs, conditioning, **kwargs):
        calls.append(None if conditioning is None else conditioning.shape)
        assert kwargs.get("acceptance") is not None       # the acceptance test it protects is passed
        return AdequacyTestOutcome(tier_adequate=adequate, decision_reason="stub", p_value=0.5)
    return AdequacyCheck("stub adjustment", test, stage="removal", needs_acceptance=True, least_squares=True)


def _setup(adequate: bool):
    rng = np.random.default_rng(0)
    sample = SelectionSample({nm: rng.normal(size=60) for nm in "abc"}, rng.normal(size=60), np.arange(60), 0)
    calls = []
    lin = Tier("linear", StubTest({"a": 0.5, "b": 0.5, "c": 0.5}), 0.02, adequacy_checks=[_check(adequate, calls)])
    nl = Tier("nonlinear", StubTest({"a": 0.0, "b": 0.0, "c": 0.0}), 0.02)
    step = lambda nm: SelectionStep(formulation=nm, association=0.5, p_value=0.001, accepted=True,
                                    n_selected_before=0, n_candidates_tested=3, dependence_lag=0, tier="linear",
                                    effective_sample_size=60.0)
    sel = SelectionResult(selected=["a"], trajectory=[step("a")])
    sel.backward = []
    tiers = {"linear": (lin, sample), "nonlinear": (nl, sample)}
    return sel, sample, lin, nl, tiers, calls


def test_a_finding_that_adds_is_checked_and_kept_when_the_adjustment_test_holds():
    sel, sample, lin, nl, tiers, calls = _setup(adequate=True)
    records = information_equivalence(sel, sample, lin, 99, 0.05, np.random.default_rng(1), tiers)
    cmp = {c["candidate"]: c for c in records[0]["comparisons"]}
    for c in ("b", "c"):
        r = cmp[c]["selected_adds_beyond_candidate"]
        assert r["adds"] and r["tier"] == "linear" and r["validity"] and r["not_tested_reason"] is None
        assert cmp[c]["relation"] == "encompassed_by_selected"
    assert calls == [(60, 1), (60, 1)]     # conditioning on C (no other member): the comparison's own set
    assert not nl.test.calls


def test_a_departure_moves_the_comparison_to_the_next_tier():
    sel, sample, lin, nl, tiers, calls = _setup(adequate=False)
    records = information_equivalence(sel, sample, lin, 99, 0.05, np.random.default_rng(1), tiers)
    for c in records[0]["comparisons"]:
        r = c["selected_adds_beyond_candidate"]
        assert r["tier"] == "nonlinear" and not r["adds"] and c["relation"] == "not_distinguished"
    assert nl.test.calls


def test_without_a_more_general_tier_a_departure_is_not_a_finding_that_it_adds():
    sel, sample, lin, nl, tiers, calls = _setup(adequate=False)
    records = information_equivalence(sel, sample, lin, 99, 0.05, np.random.default_rng(1),
                                      {"linear": tiers["linear"]})
    for c in records[0]["comparisons"]:
        r = c["selected_adds_beyond_candidate"]
        assert r["adds"] is False and "no more general tier" in r["not_tested_reason"]


def test_a_finding_that_it_does_not_add_is_not_checked():
    sel, sample, lin, nl, tiers, calls = _setup(adequate=False)
    lin.test.effects = {"a": 0.0, "b": 0.0, "c": 0.0}
    records = information_equivalence(sel, sample, lin, 99, 0.05, np.random.default_rng(1), tiers)
    assert not calls and all(not c["selected_adds_beyond_candidate"]["adds"] for c in records[0]["comparisons"])


def test_member_tests_of_a_supported_set_are_checked():
    sel, sample, lin, nl, tiers, calls = _setup(adequate=True)
    sel2 = SelectionResult(selected=["a", "b"], trajectory=[sel.trajectory[0], SelectionStep(
        formulation="b", association=0.5, p_value=0.001, accepted=True, n_selected_before=1, n_candidates_tested=2,
        dependence_lag=0, tier="linear", effective_sample_size=60.0)])
    sel2.backward = []
    comparisons = [{"selected": "a", "comparisons": [{"candidate": "c", "relation": "not_distinguished",
                                                      "selected_adds_beyond_candidate": {"adds": False}}]},
                   {"selected": "b", "comparisons": []}]
    sets = equally_supported_sets(sel2, comparisons, sample, lin, 99, 0.05, np.random.default_rng(2), tiers)
    alt = next(s for s in sets if not s["selected"])
    tested = {m: t for m, t in alt["members"].items() if not t.get("implied")}
    assert tested and all(t["validity"] for t in tested.values())

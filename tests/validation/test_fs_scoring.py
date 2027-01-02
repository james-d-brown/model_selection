"""The C11 fully synthetic score follows the method's claim (docs/methods.md, G.1 and G.6 C11): every formulation on
the claimed contribution (to the conditional mean), whatever tiers the search passed through, with the free-form
tier's own claim for a member that tier accepted. Answers are injected into the cache, so no answer is computed."""
import pytest

from validation.fully_synthetic import ondemand as O

G, MODE = "01139000", "uncensored"
MEMBERS = ["SAC_SMA", "VIC_basin", "mHm_basin", "HBV_ub", "q_sim_fuse_900", "R1", "NU"]


def _tiers(selected, tier_of):
    t = {c: dict(tier=tier_of.get(c, "linear"), role="member" if c in selected else "outsider", how="")
         for c in MEMBERS}
    t["_flags"] = []
    return t


def _cache(selected, claim, free_form=None, linear=None):
    """claim/free_form/linear: {formulation: value given the selection (outsiders) or the other members}."""
    cache = {}
    for c in MEMBERS:
        given = tuple(z for z in sorted(selected) if z != c)
        cache[O._key(G, MODE, O.CLAIM, c, given)] = dict(value=claim.get(c, 0.0), se=0.0, tol=1e-7)
        if free_form and c in free_form:
            cache[O._key(G, MODE, "free_form", c, given)] = dict(value=free_form[c], se=0.0, tol=1e-7)
        if linear and c in linear:
            cache[O._key(G, MODE, "linear", c, given)] = dict(value=linear[c], se=0.0, tol=1e-7)
    return cache


def test_an_outsider_above_the_floor_is_a_miss_even_when_the_search_ended_in_the_linear_tier():
    sel = ["HBV_ub", "mHm_basin"]
    # the linear-tier quantity of SAC_SMA is below the floor (0.011), its contribution to the conditional mean is not
    cache = _cache(sel, claim={"HBV_ub": 0.11, "mHm_basin": 0.04, "SAC_SMA": 0.036}, linear={"SAC_SMA": 0.011})
    s = O.score_final_set(G, MODE, _tiers(sel, {}), sel, cache=cache)
    assert s["false_negatives"] == {"SAC_SMA": 0.036}
    assert not s["false_positives"] and not s["correct"]


def test_a_member_below_the_floor_is_a_false_positive():
    sel = ["R1", "SAC_SMA"]
    cache = _cache(sel, claim={"SAC_SMA": 0.5, "R1": 0.0005})
    s = O.score_final_set(G, MODE, _tiers(sel, {}), sel, cache=cache)
    assert s["false_positives"] == {"R1": 0.0005}


def test_a_member_accepted_in_the_free_form_tier_meets_that_tiers_claim():
    sel = ["SAC_SMA", "mHm_basin"]
    tiers = _tiers(sel, {"SAC_SMA": "free_form", "mHm_basin": "linear"})
    above = _cache(sel, claim={"mHm_basin": 0.5, "SAC_SMA": 0.005}, free_form={"SAC_SMA": 0.03})
    assert not O.score_final_set(G, MODE, tiers, sel, cache=above)["false_positives"]
    below = _cache(sel, claim={"mHm_basin": 0.5, "SAC_SMA": 0.005}, free_form={"SAC_SMA": 0.002})
    assert O.score_final_set(G, MODE, tiers, sel, cache=below)["false_positives"] == {"SAC_SMA": 0.005}


def test_the_free_form_exception_is_only_for_members_that_tier_accepted():
    sel = ["SAC_SMA", "mHm_basin"]
    cache = _cache(sel, claim={"mHm_basin": 0.5, "SAC_SMA": 0.005}, free_form={"SAC_SMA": 0.03})
    s = O.score_final_set(G, MODE, _tiers(sel, {"SAC_SMA": "nonlinear"}), sel, cache=cache)
    assert s["false_positives"] == {"SAC_SMA": 0.005}


def test_the_score_asks_for_the_claimed_contribution_whatever_the_tiers():
    sel = ["SAC_SMA", "mHm_basin"]
    tasks = O.tasks_for(G, MODE, _tiers(sel, {"SAC_SMA": "free_form", "HBV_ub": "linear"}), sel)
    assert {t[2] for t in tasks if t[3] != "SAC_SMA"} == {O.CLAIM}
    assert sorted(t[2] for t in tasks if t[3] == "SAC_SMA") == sorted([O.CLAIM, "free_form"])
    assert len(tasks) == len(MEMBERS)          # every formulation but NU, which is never computed; SAC_SMA twice


def test_the_faithfulness_check_uses_the_claimed_contribution():
    sel = ["mHm_basin"]
    tiers = _tiers(sel, {"SAC_SMA": "free_form", "VIC_basin": "linear"})
    assert {t[2] for t in O.faithfulness_tasks(G, MODE, tiers, sel)} == {O.CLAIM}


def test_nu_adds_nothing_given_any_set_and_conditioning_on_it_changes_no_answer():
    assert O.answer(G, MODE, O.CLAIM, "NU", ["mHm_basin"], cache={}) == dict(value=0.0, se=0.0, tol=0.0)
    key = O._key(G, MODE, O.CLAIM, "SAC_SMA", ("mHm_basin",))
    cache = {key: dict(value=0.123, se=0.0, tol=1e-7)}
    assert O.answer(G, MODE, O.CLAIM, "SAC_SMA", ["NU", "mHm_basin"], cache=cache)["value"] == 0.123


@pytest.mark.parametrize("sel", [["mHm_basin"], ["mHm_basin", "NU"]])
def test_the_answers_step_computes_exactly_the_answers_the_score_reads_and_never_nu(sel, monkeypatch):
    # NU is in no construction's series: it must reach compute() neither as the candidate nor in the given set
    # (a selection can hold it, as a false positive), and the keys computed must be those the scorer looks up
    tiers = _tiers(sel, {"SAC_SMA": "free_form"})
    tasks = O.tasks_for(G, MODE, tiers, sel) + O.faithfulness_tasks(G, MODE, tiers, sel)
    assert tasks and all(t[3] != "NU" and "NU" not in t[4] for t in tasks)
    cache = {O._key(*t): dict(value=0.0, se=0.0, tol=1e-7) for t in tasks}
    first = {t[3]: 0.0 for t in O.faithfulness_tasks(G, MODE, tiers, sel)}
    second = O.faithfulness_tasks(G, MODE, tiers, sel, first)
    assert second and all(t[3] != "NU" and "NU" not in t[4] for t in second)
    cache.update({O._key(*t): dict(value=0.0, se=0.0, tol=1e-7) for t in second})
    monkeypatch.setattr(O, "compute", lambda *a, **k: (_ for _ in ()).throw(AssertionError(f"computed {a}")))
    O.score_final_set(G, MODE, tiers, sel, cache)
    O.faithfulness_pairs(G, MODE, tiers, sel, cache)

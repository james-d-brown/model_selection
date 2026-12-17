"""C11's round-by-round scoring (validation.c11.scoring) on results built by hand: the first round whose
selected set carries all the information is found across abandoned and committed tiers, and scored."""
from validation.c11.scoring import rounds, score_run

ANSWER = {"members": ["A", "B"], "equivalent": [], "nulls": ["R"]}


def step(f, tier, accepted, **kw):
    return {"formulation": f, "tier": tier, "accepted": accepted, "p_value": kw.get("p", 0.001),
            "level": 0.025, "effect": kw.get("effect", 0.3), "magnitude_unsubstantiated": kw.get("floor", False),
            "effective_sample_size": 100.0}


def result(traj, attempts, backward=(), committed="linear", selected=None):
    return {"pooled_trajectory": traj, "attempted_tiers": attempts, "pooled_backward": list(backward),
            "committed_tier": committed,
            "pooled_selected": selected if selected is not None else [s["formulation"] for s in traj if s["accepted"]]}


def test_a_further_acceptance_once_the_set_carries_all_is_a_false_selection():
    r = result([step("A", "linear", True), step("B", "linear", True), step("R", "linear", True),
                step("X", "linear", False)], [{"tier": "linear", "committed": True}])
    s = score_run(ANSWER, r)
    assert (s["fw_tier"], s["fw_outcome"], s["fw_winner"], s["fw_round"]) == ("linear", "accepted", "R", 3)


def test_a_departure_at_that_round_is_an_escalation_with_its_retest_reported():
    attempts = [{"tier": "linear", "committed": False, "reason": "tier rejected at round 3: ...",
                 "provisional_selection": ["A", "B"], "escalation_test": {"round": 3, "candidate": "R"}},
                {"tier": "nonlinear", "committed": True}]
    traj = [step("A", "nonlinear", True), step("B", "nonlinear", True), step("R", "nonlinear", False)]
    s = score_run(ANSWER, result(traj, attempts, committed="nonlinear"))
    assert (s["fw_tier"], s["fw_outcome"]) == ("linear", "escalated")
    assert (s["retest_tier"], s["retest_outcome"]) == ("nonlinear", "rejected")
    assert [r["outcome"] for r in rounds(result(traj, attempts, committed="nonlinear"))] == \
           ["accepted", "accepted", "escalated", "accepted", "accepted", "rejected"]


def test_a_tier_escalated_for_power_contributes_its_rejected_round():
    attempts = [{"tier": "linear", "committed": False, "reason": "no candidate accepted; escalate for power",
                 "provisional_selection": [], "escalation_test": {"round": 3, "candidate": "R"}},
                {"tier": "nonlinear", "committed": True}]
    traj = [step("A", "linear", True), step("B", "linear", True), step("R", "nonlinear", False)]
    s = score_run(ANSWER, result(traj, attempts, committed="nonlinear"))
    assert (s["fw_tier"], s["fw_outcome"]) == ("linear", "rejected")


def test_a_run_that_never_carries_all_contributes_no_test_and_says_why_it_stopped():
    r = result([step("A", "linear", True), step("B", "linear", False, p=0.2)],
               [{"tier": "linear", "committed": True}])
    s = score_run(ANSWER, r)
    assert s["fw_outcome"] == "never reached" and s["missed"] == "B" and s["stop_reason"] == "not significant"
    r = result([step("A", "linear", True), step("B", "linear", False, floor=True)],
               [{"tier": "linear", "committed": True}])
    assert score_run(ANSWER, r)["stop_reason"] == "below the floor"


def test_the_backward_pass_scores_the_first_test_whose_others_carry_all():
    bw = [{"formulation": "A", "given": ["B", "R"], "tier": "linear", "removed": False},
          {"formulation": "R", "given": ["A", "B"], "tier": "linear", "removed": False}]
    r = result([step("A", "linear", True), step("B", "linear", True), step("R", "linear", True),
                step("X", "linear", False)], [{"tier": "linear", "committed": True}], backward=bw)
    s = score_run(ANSWER, r)
    assert (s["bw_formulation"], s["bw_outcome"], s["bw_tier"]) == ("R", "kept", "linear")


def test_a_miss_is_explained_by_a_substitute_or_by_the_backward_pass():
    ans = {"members": ["A", "B"], "equivalent": [], "nulls": ["R"], "sources": {"A_copy": "A"}}
    r = result([step("A_copy", "linear", True), step("B", "linear", True), step("R", "linear", False)],
               [{"tier": "linear", "committed": True}])
    assert score_run(ans, r)["stop_reason"] == "a substitute was selected in its place"
    r = result([step("A", "linear", True), step("B", "linear", True), step("R", "linear", False)],
               [{"tier": "linear", "committed": True}], selected=["B"])
    s = score_run(ANSWER, r)
    assert s["missed"] == "A" and s["stop_reason"] == "removed by the backward pass"

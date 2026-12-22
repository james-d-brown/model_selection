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


FRACTIONAL = {"members": ["C_s", "C_i", "C_b"], "equivalent": [], "nulls": ["R1", "R2", "N0"]}


def test_a_redundant_acceptance_before_the_set_is_sufficient_is_counted_in_any_round():
    # as in 07060710 fractional seed 14, censored: R1 (built from C_s) accepted before C_b came in
    traj = [step("R2", "nonlinear", True), step("C_s", "nonlinear", True), step("C_i", "nonlinear", True),
            step("R1", "nonlinear", True, p=0.038), step("C_b", "nonlinear", True), step("N0", "nonlinear", False)]
    s = score_run(FRACTIONAL, result(traj, [{"tier": "nonlinear", "committed": True}], committed="nonlinear"))
    assert s["fw_round"] == 6 and s["fw_outcome"] == "rejected"          # the first sufficient round misses it
    assert s["any_round_commission"] == "nonlinear:R1" and s["any_round_tiers"] == "nonlinear"


def test_an_abandoned_tiers_provisional_acceptances_and_member_acceptances_are_not_commissions():
    attempts = [{"tier": "linear", "committed": False, "reason": "tier rejected at round 2: ...",
                 "provisional_selection": ["C_s", "R1"], "escalation_test": {"round": 3, "candidate": "C_i"}},
                {"tier": "nonlinear", "committed": True}]
    traj = [step("C_s", "nonlinear", True), step("C_i", "nonlinear", True), step("N0", "nonlinear", False)]
    s = score_run(FRACTIONAL, result(traj, attempts, committed="nonlinear"))
    assert s["any_round_commission"] == ""


def test_any_acceptance_in_the_all_null_structure_is_a_commission():
    ans = {"members": [], "equivalent": [], "nulls": ["N1", "N2"]}
    s = score_run(ans, result([step("N1", "linear", True), step("N2", "linear", False)],
                              [{"tier": "linear", "committed": True}]))
    assert s["any_round_commission"] == "linear:N1"


def test_the_null_pvalues_are_the_first_sufficient_round_and_the_first_redundant_backward_test():
    import pandas as pd
    from validation.c11.scoring import null_pvalues, summarize
    traj = [step("C_s", "linear", True), step("C_i", "linear", True), step("C_b", "linear", True),
            step("R1", "linear", False, p=0.41)]
    bw = [{"formulation": "C_s", "given": ["C_i", "C_b"], "tier": "linear", "removed": False, "p_value": 0.001},
          {"formulation": "R1", "given": ["C_s", "C_i", "C_b"], "tier": "linear", "removed": True, "p_value": 0.7}]
    s = score_run(FRACTIONAL, result(traj, [{"tier": "linear", "committed": True}], backward=bw))
    assert s["fw_p"] == 0.41 and s["bw_p"] == 0.7
    pv = null_pvalues(pd.DataFrame([{"basin": "B", **s}]))
    assert sorted(zip(pv.test, pv.p)) == [("backward", 0.7), ("forward", 0.41)]
    df = pd.DataFrame([{"basin": "B", "seed": "1", "years": "20", "mode": "censored", "structure": "fractional",
                        "step": "0", **s}])
    assert "Any round (reported)" in summarize(df) and "linear tier: 0/1" in summarize(df)


def test_a_relationship_test_escalating_for_power_keeps_the_tiers_rounds():
    # as in 07060710 fractional seed 14, censored: the nonlinear tier's effect-modification test on the last
    # candidate escalated to the CMI tier, which continued from the nonlinear tier's selection
    attempts = [{"tier": "nonlinear", "committed": False, "provisional_selection": [],
                 "reason": "tier rejected at round 6: 'N0' not accepted under the nonlinear tier, and the check for "
                           "effect modification by the selected formulations rejects for 'N0' at 0.05 (...)",
                 "escalation_test": {"round": 6, "candidate": "N0", "level": 0.05}},
                {"tier": "cmi", "committed": True}]
    traj = [step("R2", "nonlinear", True), step("C_s", "nonlinear", True), step("C_i", "nonlinear", True),
            step("R1", "nonlinear", True, p=0.038), step("C_b", "nonlinear", True), step("N0", "cmi", False, p=1.0)]
    rs = rounds(result(traj, attempts, committed="cmi"))
    assert [(r["tier"], r["winner"], r["outcome"]) for r in rs] == [
        ("nonlinear", "R2", "accepted"), ("nonlinear", "C_s", "accepted"), ("nonlinear", "C_i", "accepted"),
        ("nonlinear", "R1", "accepted"), ("nonlinear", "C_b", "accepted"), ("nonlinear", "N0", "rejected"),
        ("cmi", "N0", "rejected")]
    s = score_run(FRACTIONAL, result(traj, attempts, committed="cmi"))
    assert (s["fw_tier"], s["fw_outcome"], s["fw_round"]) == ("nonlinear", "rejected", 6)
    assert s["any_round_commission"] == "nonlinear:R1"


def test_the_share_recovered_is_of_the_closest_correct_set():
    from validation.c11.scoring import recovered_share
    members = [{"S_s", "S_i", "S_b"}, {"B", "S_i", "S_b"}, {"S_s", "B", "S_b"}, {"S_s", "S_i", "B"}]
    assert recovered_share({"S_s", "S_i", "S_b"}, members) == 1.0
    assert recovered_share({"B", "S_i"}, members) == 2 / 3
    assert recovered_share(set(), [{"C_s", "C_i", "C_b"}]) == 0.0
    s = score_run(FRACTIONAL, result([step("C_s", "linear", True), step("C_i", "linear", False, p=0.2)],
                                     [{"tier": "linear", "committed": True}]))
    assert s["recovered"] == 1 / 3
    assert score_run({"members": [], "equivalent": [], "nulls": ["N1"]},
                     result([step("N1", "linear", False)], [{"tier": "linear", "committed": True}]))["recovered"] is None


def test_commission_is_tabulated_against_recovery_by_cell():
    import pandas as pd
    from validation.c11.scoring import commission_by_recovery
    cell = {"basin": "B", "years": "20", "structure": "fractional", "mode": "censored", "step": "0"}
    df = pd.DataFrame([{**cell, "recovered": 1.0, "any_round_commission": "nonlinear:R1"},
                       {**cell, "recovered": 2 / 3, "any_round_commission": ""},
                       {**cell, "recovered": 1 / 3, "any_round_commission": None},
                       {**cell, "structure": "all_null", "recovered": None, "any_round_commission": "linear:N1"},
                       {**cell, "years": "0", "recovered": 1.0, "any_round_commission": "linear:R1"}])
    t = commission_by_recovery(df)
    assert len(t) == 2 and set(t.years) == {"0", "20"}          # record lengths are never pooled
    t = t[t.years == "20"]
    assert t.runs.iloc[0] == 3 and t.commissions.iloc[0] == 1
    assert abs(t.recovered.iloc[0] - 2 / 3) < 1e-12 and t.lower.iloc[0] < 1 / 3 < t.upper.iloc[0]


def test_the_text_summaries_report_each_record_length_separately():
    import io
    import contextlib
    import pandas as pd
    from validation.c11 import semi_synthetic as S
    row = {"basin": "B", "seed": 1, "mode": "uncensored", "structure": "one_informative", "step": 0, "error": None,
           "correct_set": True, "false_selections": "", "missed": "", "committed_tier": "linear", "selected": "F1"}
    df = pd.DataFrame([{**row, "years": 20}, {**row, "years": 0}, {**row, "years": 0, "seed": 2}])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        S.summarize(df)
    text = buf.getvalue()
    assert "Record: 20-year records" in text and "Record: the full record" in text
    assert "(1 runs)" in text and "(2 runs)" in text

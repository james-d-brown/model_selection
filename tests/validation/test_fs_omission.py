"""The FS omission scorer against a known-answers file (validation.synthetic.fs_omission)."""
import json

import pandas as pd
import pytest

from validation.synthetic import fs_omission as F

BASE = [["S_b", "S_i", "S_s"]]
COMP = [["S_b", "S_i", "S_s"], ["B", "S_b", "S_i"], ["B", "S_b", "S_s"], ["B", "S_i", "S_s"]]


def e(v, side):
    return {"value": v, "tolerance": 0.0, "side": side}


@pytest.fixture
def answers():
    # 03140000's values (uncensored linear; censored nonlinear and linear) for the sets the tests use
    a, b = "above", "below"
    unc = {"S_b,S_i,S_s": {"S_s": {"linear": e(.0006, b)}, "S_i": {"linear": e(.795, a)}, "S_b": {"linear": e(.048, a)}},
           "B,S_b,S_i": {"B": {"linear": e(.0005, b)}, "S_i": {"linear": e(.665, a)}, "S_b": {"linear": e(.0209, a)}},
           "B,S_b,S_s": {"B": {"linear": e(.724, a)}, "S_s": {"linear": e(.548, a)}, "S_b": {"linear": e(.489, a)}},
           "B,S_i,S_s": {"B": {"linear": e(.0435, a)}, "S_s": {"linear": e(.0165, b)}, "S_i": {"linear": e(.619, a)}}}
    cen = {"S_b,S_i,S_s": {"S_s": {"linear": e(0, b), "nonlinear": e(.0003, b)},
                           "S_i": {"linear": e(.933, a), "nonlinear": e(.940, a)},
                           "S_b": {"linear": e(.0014, b), "nonlinear": e(.0246, a)}}}
    return {"answers": {"composites": {"uncensored": unc, "censored": cen}}, "unsettled": []}


def row(structure, mode, kept, tier, sets, members=("S_s", "S_i", "S_b")):
    return {"basin": "03140000", "seed": 1, "years": 20, "mode": mode, "structure": structure, "step": 0,
            "committed_tier": tier, "selected": ";".join(kept), "members": ";".join(members),
            "correct_sets": json.dumps(sets), "error": None}


def test_a_member_below_the_floor_in_the_ending_tier_is_an_immaterial_miss(answers):
    out = F.score_run(row("composites", "uncensored", ["S_i", "S_b"], "linear", COMP), answers)
    assert out["material_misses"] == 0 and out["immaterial_misses"] == 1 and out["correct"] == 1.0


def test_a_member_above_the_floor_that_is_not_selected_is_a_material_miss(answers):
    out = F.score_run(row("composites", "uncensored", ["S_i"], "linear", COMP), answers)
    assert out["material_misses"] == 1 and out["correct"] == 0.0


def test_a_miss_is_scored_on_the_scale_of_the_tier_where_the_search_ended(answers):
    # censored S_b is above the floor on the nonlinear scale and below it on the linear scale
    nl = F.score_run(row("composites", "censored", ["S_i"], "nonlinear", COMP[:1]), answers)
    li = F.score_run(row("composites", "censored", ["S_i"], "linear", COMP[:1]), answers)
    assert nl["material_misses"] == 1 and nl["correct"] == 0.0
    assert li["material_misses"] == 0 and li["correct"] == 1.0


def test_among_equally_overlapping_sets_the_one_with_fewer_material_misses_is_chosen(answers):
    # {B, S_i} overlaps two sets by two; with B in S_s's place S_b is above the floor (a miss), with B in S_b's place
    # S_s is below it (immaterial), so the final set is correct
    out = F.score_run(row("composites", "uncensored", ["B", "S_i"], "linear", COMP), answers)
    assert out["chosen_set"] == "B,S_i,S_s" and out["material_misses"] == 0 and out["correct"] == 1.0


def test_a_commission_makes_the_set_incorrect(answers):
    out = F.score_run(row("composites", "uncensored", ["S_s", "S_i", "S_b", "B"], "linear", COMP), answers)
    assert out["commission"] == 1 and out["correct"] == 0.0


def test_the_all_null_structure_is_correct_only_when_nothing_is_selected(answers):
    empty = F.score_run(row("all_null", "uncensored", [], "", [], members=()), answers)
    one = F.score_run(row("all_null", "uncensored", ["T0a"], "linear", [], members=()), answers)
    assert empty["correct"] == 1.0 and one["correct"] == 0.0 and one["commission"] == 1


def test_unsettled_answers_stop_the_scoring(tmp_path, answers):
    f = tmp_path / "a.json"
    f.write_text(json.dumps({"03140000": {**answers, "unsettled": ["composites/uncensored/x"]}}))
    runs = pd.DataFrame([row("composites", "uncensored", ["S_i"], "linear", COMP)])
    with pytest.raises(ValueError):
        F.score(runs, str(f))

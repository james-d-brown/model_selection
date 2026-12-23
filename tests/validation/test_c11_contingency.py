"""C11 contingency scores (validation.c11.contingency): each count against a hand-worked case from the
construction's answers (docs/methods.md, G.6 C11 and G.8)."""
import json

import numpy as np
import pandas as pd

from validation.c11 import contingency as K

MEM = ["S_s", "S_i", "S_b"]
ONE = [MEM]
COMPOSITE = [MEM] + [[("B" if y == x else y) for y in MEM] for x in MEM]


def test_a_redundant_formulation_beside_its_source_is_a_commission_and_without_it_a_substitution():
    c = K.score("near_copies", MEM, ONE, ["S_s", "S_i", "S_b", "S_i_copy"], 20)
    assert (c["commission"], c["substitution"], c["fn"], c["correct"]) == (1, 0, 0, 0.0)
    c = K.score("near_copies", MEM, ONE, ["S_s", "S_b", "S_i_copy"], 20)
    assert (c["commission"], c["substitution"], c["fn"], c["tp"]) == (0, 1, 1, 2)
    # nulls given the others selected: R1 (source S_s, selected) and the copy (source S_i, not); R2 needs all
    assert c["nulls"] == 1 and c["neg"] == 3


def test_n0_is_always_a_commission_and_is_not_offered_on_the_full_record():
    c = K.score("shared_errors", MEM, ONE, ["S_s", "N0"], 20)
    assert (c["commission"], c["fn"], c["neg"]) == (1, 2, 3)
    assert "N0" not in K.offered("shared_errors", MEM, 0) and K.score("shared_errors", MEM, ONE, MEM, 0)["neg"] == 2


def test_the_composite_in_place_of_one_part_is_correct_and_with_all_its_parts_one_commission():
    c = K.score("composites", MEM, COMPOSITE, ["B", "S_i", "S_b"], 20)
    assert (c["correct"], c["commission"], c["fn"], c["composite_in_place"]) == (1.0, 0, 0, 0.0)
    c = K.score("composites", MEM, COMPOSITE, ["B", "S_s", "S_i", "S_b"], 20)
    assert (c["correct"], c["commission"], c["fp"], c["tp"]) == (0.0, 1, 1, 3)
    c = K.score("composites", MEM, COMPOSITE, ["B", "S_i"], 20)          # the composite in place of two parts
    assert (c["tp"], c["fn"], c["commission"], c["composite_in_place"]) == (2, 1, 0, 1.0)
    assert K.score("composites", MEM, COMPOSITE, ["B"], 20)["composite_in_place"] == 1.0


def test_every_selection_in_the_all_null_structure_is_a_commission():
    c = K.score("all_null", [], [[]], ["R1", "N0a"], 20)
    assert (c["commission"], c["nulls"], c["correct"], c["pos"]) == (2, 3, 0.0, 0)
    assert K.score("all_null", [], [[]], [], 20)["correct"] == 1.0


def test_r2_is_a_commission_only_beside_all_the_members():
    c = K.score("fractional", ["C_s", "C_i", "C_b"], [["C_s", "C_i", "C_b"]], ["C_i", "C_b", "R2"], 20)
    assert (c["commission"], c["substitution"], c["fn"]) == (0, 1, 1)
    c = K.score("fractional", ["C_s", "C_i", "C_b"], [["C_s", "C_i", "C_b"]], ["C_s", "C_i", "C_b", "R2"], 20)
    assert (c["commission"], c["substitution"]) == (1, 0)


def test_pooled_rates_weight_the_basins_equally_and_basin_rates_are_ratios_of_totals():
    t = pd.DataFrame({"basin": ["a"] * 4 + ["b"], "years": 20, "structure": "one_informative", "step": 0, "rule": "x",
                      "fn": [1, 0, 0, 0, 1], "pos": [1, 1, 1, 1, 1], "commission": 0})
    out = K.rates(t, {"miss_rate": ("fn", "pos")}, ["years", "design", "rule"], n_boot=50)
    by = out.set_index("basin").miss_rate
    assert by["a"] == 0.25 and by["b"] == 1.0 and by["all"] == 0.625


def test_the_method_brackets_drop_immaterial_misses_and_the_substitutes_standing_in_for_them():
    runs = pd.DataFrame([{"basin": "1", "seed": 1, "years": 20, "mode": "uncensored", "structure": "near_copies",
                          "step": 0, "selected": "S_s;S_b;S_i_copy", "members": "S_s;S_i;S_b",
                          "correct_sets": json.dumps(ONE), "error": None}])
    dif = pd.DataFrame([{"basin": "1", "seed": 1, "years": 20, "mode": "uncensored", "structure": "near_copies",
                         "step": 0, "member": m, "outcome": o, "source": "accepted" if o == "selected" else "extra round",
                         "material": mat, "tier": "linear", "effect": e, "p_value": p, "level": 0.05,
                         "effective_sample_size": 100.0, "n_candidates_tested": 3, "n_blocks": 10.0, "given": "",
                         "floor": 0.02, "error": None, "trace": None}
                        for m, o, mat, e, p in (("S_s", "selected", "yes", 0.5, 0.001),
                                                ("S_b", "selected", "yes", 0.3, 0.001),
                                                ("S_i", "missed", "no", 0.005, 0.4))])
    m = K.method_brackets(runs, dif).iloc[0]
    assert (m.fn, m.substitution) == (1, 1)                  # strict: the original missed, the copy a substitution
    assert (m.fn_upper, m.pos_upper, m.substitution_upper, m.correct_upper) == (0, 2, 0, 1.0)
    dif.loc[dif.member == "S_i", ["material", "effect"]] = ["yes", 0.05]   # above the floor, not significant
    m = K.method_brackets(runs, dif).iloc[0]
    assert (m.fn_upper, m.fn_potential, m.substitution_upper) == (1, 0, 1)

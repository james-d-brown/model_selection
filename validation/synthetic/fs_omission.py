"""INTERIM (23 Dec): the omission rule below scores against each equivalent set's members; it is to be replaced by
the correct sets per tier (Markov boundaries with the floor, c11_answers.correct_sets) before any scoring. Do not use
for results yet.

C11 on the fully synthetic structures, scored against the known answers (docs/methods.md, G.6 C11: Fully synthetic
test; G.8).

The known answers (validation/synthetic/data/c11_known_answers.json, written by
python -m validation.synthetic.c11_answers GAUGE --collect ...) give, for each basin, structure, mode and equivalent
minimal set, each member's contribution given the other members of its set in every tier, and its side of the
acceptance floor. A realization is scored as follows.

- Commission, as in the semi-synthetic scores (validation.c11.contingency): a formulation that adds nothing given
  the other formulations selected (the FS runs' independent draw of the truth, T0, plays N0's part at every record
  length; in the all-null structure T0a, T0b and R1 are all null).
- Omission: among the equivalent minimal sets, the one with the largest overlap with the final set (ties: the fewest
  material misses). Its known-answer members are those whose contribution is above the floor on the scale of the
  tier in which the search ended (C11: a miss is scored against that tier's scale). A material miss is a
  known-answer member not selected; a member below the floor that is not selected is an immaterial miss.
- A correct final set: no commission, no substitution, and every known-answer member of one equivalent set
  selected, with nothing outside that set.
- The rate at which each member is selected, for the plots against the effective sample size.

An answer whose side of the floor is unsettled stops the scoring (C11: it is calculated more finely first).

Usage (any machine, no setup): python -m validation c11_fs_score [--root ROOT] [--answers PATH]; reads
selection_output/small_scale_study/c11_fully_synthetic/runs.csv and writes beside it fs_omission_realizations.csv
and fs_omission_summary.csv (rates by record length, mode, structure and step, per basin and pooled, with 95%
bootstrap intervals over whole realizations).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from validation.c11 import contingency as CT

ANSWERS = os.path.join(os.path.dirname(__file__), "data", "c11_known_answers.json")
TIER = {"linear": "linear", "nonlinear": "nonlinear", "cmi": "free_form", "free_form": "free_form"}
RATES = {
    "commission_rate": ("commission", "nulls"), "share_with_commission": ("any_commission", None),
    "material_miss_rate": ("material_misses", "known_members"), "immaterial_miss_rate": ("immaterial_misses",
                                                                                      "below_floor_members"),
    "correct_set": ("correct", None), "substitution_rate": ("substitution", "neg"),
}


def _fs_names(structure: str, kept: set) -> set:
    """The FS names in the semi-synthetic scorer's terms: T0 as N0 (all-null: T0a, T0b as N0a, N0b)."""
    ren = {"T0": "N0", "T0a": "N0a", "T0b": "N0b"}
    return {ren.get(k, k) for k in kept}


def score_run(row, answers: dict) -> dict:
    """One FS realization's counts against the basin's known answers."""
    structure, mode = row["structure"], row["mode"]
    kept = set(CT.names(row["selected"]))
    members = CT.names(row["members"])
    sets = [set(s) for s in json.loads(row["correct_sets"])] if isinstance(row["correct_sets"], str) else []
    years_flag = 1 if structure in ("fractional", "shared_errors") else row["years"]
    c = CT.score(structure, members, [sorted(s) for s in sets], _fs_names(structure, kept), years_flag)
    out = {k: c[k] for k in ("commission", "nulls", "substitution", "neg")}
    out["any_commission"] = float(c["commission"] > 0)
    out.update(material_misses=0, known_members=0, immaterial_misses=0, below_floor_members=0, correct=0.0,
               ending_tier="", chosen_set="")
    for m in members:
        out[f"selected_{m}"] = float(m in kept)
    if structure == "all_null":
        out["correct"] = float(not kept)
        return out
    tier = TIER.get(str(row["committed_tier"]), None)
    A = answers["answers"].get(structure, {}).get(mode)
    if A is None:
        raise KeyError(f"no known answers for {row['basin']} {structure} {mode}")
    if tier is None:
        # nothing was selected beyond the first round's search: score against the linear tier, where it ended
        tier = "linear"
    out["ending_tier"] = tier

    def tally(s):
        ans = A[",".join(sorted(s))]
        above = {m for m in s if ans[m][tier]["side"] == "above"}
        return above, s - above

    best = None
    for s in sets:
        above, below = tally(s)
        key = (len(kept & s), -len(above - kept))
        if best is None or key > best[0]:
            best = (key, s, above, below)
    _, s, above, below = best
    out.update(material_misses=len(above - kept), known_members=len(above), immaterial_misses=len(below - kept),
               below_floor_members=len(below), chosen_set=",".join(sorted(s)))
    out["correct"] = float(c["commission"] == 0 and c["substitution"] == 0 and above <= kept and kept <= s)
    return out


def score(runs: pd.DataFrame, answers_file: str = ANSWERS) -> pd.DataFrame:
    allans = json.load(open(answers_file))
    rows = []
    for _, r in runs[runs.error.isna()].iterrows():
        b = str(r["basin"]).zfill(8)
        if b not in allans:
            raise KeyError(f"no known answers for basin {b} in {answers_file}")
        if allans[b].get("unsettled"):
            raise ValueError(f"{b}: answers not settled: {allans[b]['unsettled']}")
        rows.append({**{k: r[k] for k in ("basin", "seed", "years", "mode", "structure", "step")},
                     **score_run(r, allans[b])})
    t = pd.DataFrame(rows)
    t["basin"] = t.basin.astype(str).str.zfill(8)
    return t


def main(argv=None):
    import argparse
    from validation.small_scale_study import paths
    from validation.synthetic.fs_c11 import STUDY_DIR
    from validation.c11.semi_synthetic import COLUMNS
    from model_selection.batch import read
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=os.environ.get("ROOT", "/work"))
    ap.add_argument("--answers", default=ANSWERS)
    a = ap.parse_args(argv)
    d = os.path.join(paths(a.root)["out"], STUDY_DIR)
    runs = read(os.path.join(d, "runs.csv"), COLUMNS)
    t = score(runs, a.answers)
    t.to_csv(os.path.join(d, "fs_omission_realizations.csv"), index=False)
    sel = {f"selected_{m}": (f"selected_{m}", None) for m in sorted({c[9:] for c in t.columns
                                                                     if c.startswith("selected_")})}
    summ = CT.rates(t.fillna({k[0]: 0.0 for k in sel.values()}), {**RATES, **sel},
                    ["years", "mode", "structure", "step"])
    summ.to_csv(os.path.join(d, "fs_omission_summary.csv"), index=False)
    print(f"{len(t)} realizations scored; wrote fs_omission_realizations.csv and fs_omission_summary.csv in {d}")


if __name__ == "__main__":
    main()

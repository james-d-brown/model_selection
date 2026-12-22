"""C11, semi-synthetic test (Appendix G, G.6, C11): each structure of validation.c11.structures on a basin
and realization, uncensored and censored, through the pipeline as released (run_pooled_analysis with the
cascade), scored against the structure's answer. The orchestration (which basins, realizations and
structures, and where results go) is in the study modules (validation.small_scale_study).

The answers are fixed by construction and hold on any scale, the pipeline's square-root scale included:
a redundant formulation is a function of members (times independent noise), so it adds nothing given them.
How much a member adds is not calculable here (its other components pass through the model), so only what
needs no amount is scored here, on the final set:
  false selection   a redundant formulation in the final set while every member it was built from is in it
                    too; any selection in the all-null structure.
Reported: the rate of a correct final set (exactly one of the sets fixed by construction), missed members
and substitutes (a redundant formulation selected while a source member is missing); for the near-copies,
how often the original, the copy or both are kept, against the copy's own error size. Each run's whole
result is also kept (a compressed JSON file per run), so that C11's round-by-round criteria (the round
whose selected set first carries all the information, the tier that tested it, and the backward pass) can
be scored from it without rerunning.

prepare_basin chooses a basin's error sizes and members once (structures.choose_sizes).
(From scripts/validation/run_c11.py.)
"""
from __future__ import annotations

import json
import time
import traceback
import warnings

import numpy as np
import pandas as pd

from validation.c11.structures import STRUCTURES

COLUMNS = ["basin", "seed", "years", "mode", "structure", "step", "committed_tier", "selected", "members",
           "copy_sd", "exchangeable_reported", "correct_sets", "correct_set", "false_selections", "substitutes",
           "missed", "minutes", "peak_gb", "error", "trace"]
KEY = ["basin", "seed", "years", "mode", "structure", "step"]


def score(ans, final: set, tier: str | None, mode: str) -> dict:
    """The run's final set against the sets fixed by construction, in every tier and mode: the members, or
    the composite B in place of one of them (B is their mean). A false selection is a formulation that
    adds nothing given formulations also selected: R1 given the first member, R2 and B given all the
    members, the near-copy given its original; N0 given anything; anything in the all-null structure. A redundant formulation
    selected while one of its sources is missing is a substitute (the copy in the original's place
    included: whether the two are distinguishable is an amount, tested on the fully synthetic series)."""
    members = list(ans["members"])
    sources = {"R1": set(members[:1]), "R2": set(members)} if members else {}
    sources.update({f: set([src] if isinstance(src, str) else src) for f, src in ans.get("sources", {}).items()})
    sources.update({f: set() for f in ans.get("nulls", []) if f not in sources})   # N0: adds nothing given anything
    if not members:                                   # all null
        false, subs = sorted(final), []
    else:
        false = sorted(r for r, src in sources.items() if r in final and src <= final)
        subs = sorted(r for r, src in sources.items() if r in final and not src <= final)
    sets = [set(x) for x in ans["equivalent"]] or [set(members)]
    correct = any(final == x for x in sets)
    missed = [] if any(x <= final for x in sets) else sorted(min((x - final for x in sets), key=len))
    if correct:
        subs = []
    return {"correct_set": correct, "false_selections": ";".join(false), "substitutes": ";".join(subs),
            "missed": ";".join(missed), "correct_sets": json.dumps([sorted(x) for x in sets])}

def ans_json(ans):
    """The structure's answer, without its data, in a form JSON can hold (sets become sorted lists)."""
    if isinstance(ans, dict):
        return {str(k): ans_json(v) for k, v in ans.items()}
    if isinstance(ans, (set, frozenset)):
        return sorted(ans_json(v) for v in ans)
    if isinstance(ans, (list, tuple)):
        return [ans_json(v) for v in ans]
    if isinstance(ans, (np.floating, np.integer)):
        return ans.item()
    return ans if isinstance(ans, (str, int, float, bool, type(None))) else str(ans)


def prepare_basin(task):
    basin, years, opts = task
    warnings.simplefilter("ignore")
    t0 = time.time()
    try:
        import json
        from validation.c11.structures import choose_sizes
        from validation.truth import Basin
        b = Basin(opts["exe"], opts["runs"], opts["daily"], basin)
        sizes, margins = choose_sizes(b, seed=0, years=years)
        clean = {"version": int(sizes["version"]), "obs_log_sd": float(sizes["obs_log_sd"]),
                 "shared_sd": float(sizes["shared_sd"]), "drop": list(sizes["drop"]),
                 "drop_fractional": list(sizes["drop_fractional"]),
                 "near_copy_sd": [float(v) for v in sizes.get("near_copy_sd", [])]}
        return {"basin": basin, "sizes": json.dumps(clean), "margins": json.dumps({k: round(float(v), 5) for k, v in
                                                                                 margins.items()}),
                "minutes": (time.time() - t0) / 60}
    except Exception as e:
        return {"basin": basin, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-800:]}


def config(seed, threads=1):
    """The pipeline's configuration for every C11 semi-synthetic run, as released, with pure cost for this test
    switched off: the comparisons (reported only; this test scores the final set against the equivalent sets
    fixed by construction, not the method's classes) and the accepted winners' relationship tests
    (information only). Neither changes a selection or its draws. The pipeline sets its thread count from
    the configuration (selection.stage)."""
    from model_selection.selection import SelectionConfig
    return SelectionConfig(measure="cascade", seed=seed, n_jobs=threads, equivalence_checks=False,
                           information_checks=False)


def run_task(task):
    basin, seed, years, mode, name, step, opts = task
    warnings.simplefilter("ignore")
    t0 = time.time()
    row = {"basin": basin, "seed": seed, "years": years, "mode": mode, "structure": name, "step": step}
    try:
        from model_selection.parallel import set_workers
        from model_selection.pipeline.pooled.pathway import run_pooled_analysis
        from model_selection.preprocessing.censoring import Censoring
        from validation.c11.structures import structure
        from validation.truth import Basin
        set_workers(opts.get("threads", 1))
        b = Basin(opts["exe"], opts["runs"], opts["daily"], basin)
        import json
        data, ans = structure(b, seed, name, years=years, step=step,
                              sizes=json.loads(opts["sizes"][basin]) if basin in opts.get("sizes", {}) else None)
        res = run_pooled_analysis(data, config(seed, opts.get("threads", 1)),
                                  censoring=Censoring(0.9) if mode == "censored" else None)
        final = set(res.selection.selected)
        scored = score(ans, final, res.committed_tier, mode)
        if opts.get("keep"):                          # the whole result, for scoring C11 round by round later
            import gzip
            from model_selection.pipeline.results import pooled_result_to_dict
            import os
            result = pooled_result_to_dict(res)
            kept = {"answer": ans_json(ans), "result": result}
            os.makedirs(f"{opts['keep']}/{basin}", exist_ok=True)
            path = f"{opts['keep']}/{basin}/s{seed}_y{years}_{mode}_{name}_{step}.json.gz"
            if ans["members"]:
                # The diagnostic of what the deciding round saw for each member (validation.c11.difficulty)
                # runs after the run's own selection, so nothing in it changes the run. It is off by default
                # (opts "difficulty"), as its extra rounds are costly. Off, the realization's series are kept
                # when the diagnostic would need an extra round, so that it can run later without the model.
                from validation.c11 import difficulty as D
                if opts.get("difficulty"):
                    missed = set(scored["missed"].split(";")) if scored["missed"] else set()
                    kept["difficulty"] = D.member_rows(result, ans, final, missed, data, mode, seed,
                                                       opts.get("threads", 1))
                elif D.needs_extra_round(result, ans["members"]):
                    D.save_series(data, D.series_path(path))
            with gzip.open(path, "wt", encoding="utf-8") as fh:
                json.dump(kept, fh, default=str)
        row.update(committed_tier=res.committed_tier, selected=";".join(sorted(final)),
                   members=";".join(ans["members"]),
                   copy_sd=ans.get("copy_sd"),
                   exchangeable_reported=json.dumps((getattr(res.selection, "classes", None) or {}).get(
                       "exchangeable", {})),
                   **scored)
    except Exception as e:
        row.update(error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-800:])
    row["minutes"] = (time.time() - t0) / 60
    return row


def record_label(years) -> str:
    """The record length as the reports name it: 'N-year records', or 'the full record' for 0."""
    y = int(years) if str(years) not in ("", "nan", "None") else 0
    return f"{y}-year records" if y else "the full record"


def near_copy_summary(df):
    """C5 on the semi-synthetic near-copies, by step (the copy's own error size): the share of runs where
    the original is kept without the copy, the copy without the original, both, and the method reports the
    two as exchangeable. Reported: the steps' amounts against the floor are not calculable here."""
    g = df[(df.structure == "near_copies")].copy()
    if g.empty:
        return
    sel = g.selected.fillna("").astype(str).str.split(";")
    orig = sel.apply(lambda x: "S_i" in x)
    cop = sel.apply(lambda x: "S_i_copy" in x)
    rep = g.exchangeable_reported.fillna("{}").apply(json.loads)
    g["reported"] = rep.apply(lambda e: "S_i_copy" in e.get("S_i", []) or "S_i" in e.get("S_i_copy", []))
    g["orig_only"], g["copy_only"], g["both"] = orig & ~cop, cop & ~orig, orig & cop
    g["copy_sd"] = pd.to_numeric(g.copy_sd)
    print("  near-copies (C5), by step (reported):")
    print(g.groupby(["mode", "step"]).agg(copy_sd=("copy_sd", "median"), runs=("step", "size"),
                                         original_only=("orig_only", "mean"), copy_only=("copy_only", "mean"),
                                         both=("both", "mean"), exchangeable=("reported", "mean")).round(3).to_string())


def summarize(df):
    """The final sets by structure and mode, one block per record length (the lengths are never pooled)."""
    for years, g in df.groupby(df.years.astype(int)):
        print(f"Record: {record_label(years)}")
        _summarize_one(g)


def _summarize_one(df):
    err = df[df.error.notna()]
    if len(err):
        print(f"{len(err)} failed; first: {err.iloc[0]['error']}")
    df = df[df.error.isna()].copy()
    yes = lambda c: df[c].astype(str).str.lower().eq("true")
    df["ok"] = yes("correct_set")
    df["fs"] = df.false_selections.fillna("").astype(str).str.len() > 0
    df["ms"] = df.missed.fillna("").astype(str).str.len() > 0
    for key, g in df.groupby(["structure", "mode"]):
        print(f"  {key[0]:16s} {key[1]:10s}: false selection {g.fs.mean():.3f} ({len(g)} runs); reported: correct "
              f"set {g.ok.mean():.3f}, missed {g.ms.mean():.3f}; tiers {g.committed_tier.value_counts().to_dict()}")
    near_copy_summary(df)

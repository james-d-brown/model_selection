"""C11's measures, scored round by round from each run's kept result (Appendix G, G.6, C11; semi-synthetic
test). Nothing is rerun: every quantity comes from the result the pipeline recorded.

The answer of every structure is fixed by construction (validation.c11.structures): the sets that carry all
the information the formulations hold (the members, or an equivalent set with the composite in place of one
of them). A selected set "carries all the information" when it contains one of them.

The search as made is rebuilt as a list of rounds, in order: the rounds of a tier abandoned after the linear
adjustment test departed (its provisional selection, then the departing round), the rejected round that
ended a tier before an escalation for power, and the rounds of the committed tier.

Errors of commission, forward: the run's first round whose selected set carries all the information
contributes one test, in the tier that made it. Its outcome is
    accepted   a further formulation was accepted (with the linear adjustment test keeping the tier): a
               false selection, since every remaining formulation adds nothing (C11);
    rejected   none was accepted;
    escalated  the linear adjustment test departed, so the tier was not kept and the round was retested in
               the next tier: no acceptance in this tier, and the retest's outcome is reported (C11 bounds it
               by the probability that the escalation was false).
A run that never reaches such a round contributes no test (its number is reported). C11's pass applies to the
rounds made in the linear tier; the others are reported.

Errors of commission, backward: in the backward pass, the first selected formulation tested whose others
already carry all the information is kept (a false keep) or removed.

Errors of omission (reported; no known answer at a finite record): whether the final set is correct, the
members missed, and why: the forward search found a sufficient set that the backward pass then reduced; a
substitute (a near-copy or a redundant formulation, not the composite, which belongs to equivalent sets)
was selected in a member's place; or the
search stopped with the member as the last round's winner, below the floor or not significant; or with
another formulation as that winner. The last round's p-value against its level, its effect against the
floor and its effective sample size are recorded.

    python -m validation.c11.scoring RESULTS_DIR [--alpha 0.05]
writes RESULTS_DIR/../scores.csv (one row per run) and scores.txt (the rates, with exact binomial bounds).
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import beta


def _sets(answer: dict) -> list[set]:
    members = list(answer.get("members") or [])
    return [set(x) for x in answer.get("equivalent") or []] or [set(members)]


def carries_all(selected: set, sets: list[set]) -> bool:
    return any(s <= selected for s in sets)


def rounds(result: dict) -> list[dict]:
    """The search's rounds, in the order made: tier, the selected set before the round, the round's first
    test's outcome (accepted, rejected, escalated) and its winner."""
    out, traj = [], result.get("pooled_trajectory") or []
    attempts = result.get("attempted_tiers") or []
    for att in attempts:
        tier = att["tier"]
        if att.get("committed"):
            sel: set = set()
            for st in traj:
                if st["tier"] != tier and st["accepted"]:      # carried from a tier escalated for power
                    sel.add(st["formulation"])
                    continue
                out.append({"tier": st["tier"], "before": set(sel), "winner": st["formulation"],
                            "outcome": "accepted" if st["accepted"] else "rejected"})
                if st["accepted"]:
                    sel.add(st["formulation"])
            break
        prov = att.get("provisional_selection") or []
        restarts = bool(prov) or str(att.get("reason", "")).startswith("tier rejected")
        if restarts:                                  # the linear adjustment test departed: the tier is abandoned
            for i, f in enumerate(prov):
                out.append({"tier": tier, "before": set(prov[:i]), "winner": f, "outcome": "accepted"})
            esc = att.get("escalation_test") or {}
            out.append({"tier": tier, "before": set(prov), "winner": esc.get("candidate"), "outcome": "escalated"})
        else:                                         # escalated for power: its accepted steps are carried
            acc = [st["formulation"] for st in traj if st["tier"] == tier and st["accepted"]]
            for i, f in enumerate(acc):
                out.append({"tier": tier, "before": set(acc[:i]), "winner": f, "outcome": "accepted"})
            esc = att.get("escalation_test") or {}
            out.append({"tier": tier, "before": set(acc), "winner": esc.get("candidate"),
                        "outcome": "rejected"})
    return out


def score_run(answer: dict, result: dict) -> dict:
    sets = _sets(answer)
    rs = rounds(result)
    row: dict = {"committed_tier": result.get("committed_tier"), "n_rounds": len(rs)}
    first = next((i for i, r in enumerate(rs) if carries_all(r["before"], sets)), None)
    if first is None:
        row.update(fw_tier=None, fw_outcome="never reached")
    else:
        r = rs[first]
        row.update(fw_tier=r["tier"], fw_outcome=r["outcome"], fw_winner=r["winner"],
                   fw_round=len(r["before"]) + 1)
        if r["outcome"] == "escalated":               # the retest: the next round in a later tier that carries all
            nxt = next((q for q in rs[first + 1:] if q["tier"] != r["tier"] and carries_all(q["before"], sets)),
                       None)
            row.update(retest_tier=nxt and nxt["tier"], retest_outcome=nxt["outcome"] if nxt else "never reached")
    bw = next((b for b in result.get("pooled_backward") or []
               if not b.get("untestable") and carries_all(set(b.get("given") or []), sets)), None)
    if bw is not None:
        row.update(bw_tier=bw.get("tier"), bw_formulation=bw["formulation"],
                   bw_outcome="kept" if not bw.get("removed") else "removed")
    final = set(result.get("pooled_selected") or [])
    row["correct_set"] = any(final == s for s in sets)
    traj = result.get("pooled_trajectory") or []
    stop = traj[-1] if traj and not traj[-1]["accepted"] else None
    # the fewest members that would complete a sufficient set; where several sets need as few, the one
    # containing the last round's winner, if any, so that the reason below names the member it tested
    gaps = [s - final for s in sets] if not carries_all(final, sets) else []
    fewest = min((len(g) for g in gaps), default=0)
    options = [g for g in gaps if len(g) == fewest]
    need = next((g for g in options if stop is not None and stop["formulation"] in g), options[0] if options else set())
    row["missed"] = ";".join(sorted(need))
    if stop is not None:
        row.update(stop_winner=stop["formulation"], stop_tier=stop["tier"], stop_p=stop.get("p_value"),
                   stop_level=stop.get("level"), stop_effect=stop.get("effect"),
                   stop_floor=bool(stop.get("magnitude_unsubstantiated")),
                   stop_ess=stop.get("effective_sample_size"))
    if need:
        forward = {st["formulation"] for st in traj if st["accepted"]}
        members = list(answer.get("members") or [])
        sources = {"R1": set(members[:1]), "R2": set(members)} if members else {}
        sources.update({f: set([s] if isinstance(s, str) else s) for f, s in (answer.get("sources") or {}).items()})
        sources.update({f: set() for f in answer.get("nulls") or [] if f not in sources})
        if carries_all(forward, sets):
            reason = "removed by the backward pass"
        elif any(f in final and sources[f] & need and not any(f in s for s in sets) for f in sources):
            reason = "a substitute was selected in its place"
        elif stop is not None and stop["formulation"] in need:
            reason = "below the floor" if stop.get("magnitude_unsubstantiated") else "not significant"
        else:
            reason = "a member was not the last round's winner"
        row["stop_reason"] = reason
    return row


_NAME = re.compile(r"s(?P<seed>\d+)_y(?P<years>\d+)_(?P<mode>uncensored|censored)_(?P<structure>.+)_(?P<step>\d+)\.json\.gz$")


def score_dir(results_dir: str) -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*", "*.json.gz"))):
        m = _NAME.search(os.path.basename(path))
        if not m:
            continue
        with gzip.open(path, "rt") as f:
            d = json.load(f)
        rows.append({"basin": os.path.basename(os.path.dirname(path)), **m.groupdict(),
                     **score_run(d["answer"], d["result"])})
    return pd.DataFrame(rows)


def _bounds(k: int, n: int) -> tuple[float, float]:
    """Exact (Clopper-Pearson) two-sided 95% bounds: the lower and upper 97.5% bounds."""
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return lo, hi


def summarize(df: pd.DataFrame, alpha: float = 0.05) -> str:
    """The rates, pooled and by basin, structure and mode: forward commission by tier (with C11's pass rule
    on the linear tier, indicative at these counts), backward commission, and the final sets."""
    lines = []
    if df.empty:
        return "no runs\n"
    lines.append(f"{len(df)} runs; level alpha = {alpha}; pass (indicative at these counts): upper 97.5% bound "
                 f"< 1.5 alpha = {1.5 * alpha:.3f}\n")

    def rate(sub, what, ok):
        k, n = int(what(sub).sum()), len(sub)
        if n == 0:
            return "no tests"
        lo, hi = _bounds(k, n)
        verdict = "" if not ok else (" pass" if hi < 1.5 * alpha else (" fail" if lo > 1.5 * alpha else " undetermined"))
        return f"{k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]{verdict}"

    reached = df[df.fw_outcome != "never reached"]
    lines.append("Forward: the first round whose selected set carries all the information")
    lines.append(f"  runs that never reach such a round: {int((df.fw_outcome == 'never reached').sum())} of {len(df)}")
    for tier in ("linear", "nonlinear", "free-form", "cmi"):
        sub = reached[reached.fw_tier == tier]
        if len(sub):
            lines.append(f"  {tier} tier: further formulation accepted {rate(sub, lambda s: s.fw_outcome == 'accepted', tier == 'linear')}")
            esc = sub[sub.fw_outcome == "escalated"]
            if len(esc):
                lines.append(f"    escalated: {len(esc)}; retest accepted: {int((esc.retest_outcome == 'accepted').sum())}, "
                             f"rejected: {int((esc.retest_outcome == 'rejected').sum())}, "
                             f"never reached: {int((esc.retest_outcome == 'never reached').sum())}")
    bw = df[df.bw_outcome.notna()] if "bw_outcome" in df else df.iloc[:0]
    lines.append("Backward: the first formulation tested whose others carry all the information")
    if len(bw):
        for tier in sorted(bw.bw_tier.dropna().unique()):
            sub = bw[bw.bw_tier == tier]
            lines.append(f"  {tier} tier: kept {rate(sub, lambda s: s.bw_outcome == 'kept', tier == 'linear')}")
    else:
        lines.append("  no such test")
    lines.append(f"Final set correct: {rate(df, lambda s: s.correct_set == True, False)}")
    miss = df[df.missed.astype(str) != ""]
    if len(miss):
        lines.append("Why the search stopped short (runs with a member missing):")
        for reason, n in miss.stop_reason.value_counts().items():
            lines.append(f"  {reason}: {n}")
    lines.append("")
    lines.append("By basin, structure and mode: runs; first sufficient round's tier and outcome (accepted/rejected/"
                 "escalated/never); backward kept/removed; correct final sets; members missed")
    for (b, st, m), g in df.groupby(["basin", "structure", "mode"]):
        oc = g.fw_outcome.value_counts()
        tiers = ",".join(sorted(g.fw_tier.dropna().unique()))
        bwk = (g.bw_outcome == "kept").sum() if "bw_outcome" in g else 0
        bwr = (g.bw_outcome == "removed").sum() if "bw_outcome" in g else 0
        lines.append(f"  {b} {st:16s} {m:10s} n={len(g):3d}  {tiers or '-':10s} acc {oc.get('accepted', 0)} "
                     f"rej {oc.get('rejected', 0)} esc {oc.get('escalated', 0)} never {oc.get('never reached', 0)}  "
                     f"bw kept {bwk} removed {bwr}  correct {int(g.correct_set.sum())}/{len(g)}  "
                     f"missed {';'.join(sorted(set(';'.join(g.missed.astype(str)).split(';')) - {''})) or '-'}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir")
    ap.add_argument("--alpha", type=float, default=0.05)
    a = ap.parse_args(argv)
    df = score_dir(a.results_dir)
    out = os.path.dirname(os.path.abspath(a.results_dir.rstrip("/\\")))
    df.to_csv(os.path.join(out, "scores.csv"), index=False)
    text = summarize(df, a.alpha)
    with open(os.path.join(out, "scores.txt"), "w") as f:
        f.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()

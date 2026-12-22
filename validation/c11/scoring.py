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

Errors of commission, any round (reported): runs with a standing acceptance, in any round, of a formulation
that adds nothing given the set selected before it (redundant_acceptances), which includes a redundant
formulation accepted after its sources but before the set carries all the information.

Calibration (reported): null_pvalues.png, the distribution of the p-values of the tests whose null holds by
construction (the first sufficient round's winner and the backward pass's first redundant test), by basin,
test and tier, against the uniform distribution.

Recovery (reported): the share of the closest correct set in the final set (recovered_share), a lower bound
on power, since a member whose contribution is below the floor still counts as one to find. Against it,
commission_by_recovery.png and .csv show the rate of commissions in any round, one point per basin,
structure, mode and step, so that commission rising with power would show.

Errors of omission (reported; no known answer at a finite record): whether the final set is correct, the
members missed, and why: the forward search found a sufficient set that the backward pass then reduced; a
substitute (a near-copy or a redundant formulation, not the composite, which belongs to equivalent sets)
was selected in a member's place; or the
search stopped with the member as the last round's winner, below the floor or not significant; or with
another formulation as that winner. The last round's p-value against its level, its effect against the
floor and its effective sample size are recorded.

    python -m validation.c11.scoring RESULTS_DIR [--alpha 0.05]
writes RESULTS_DIR/../scores.csv (one row per run), scores.txt (the rates, with exact binomial bounds),
null_pvalues.png, commission_by_recovery.csv and commission_by_recovery.png.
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
    test's outcome (accepted, rejected, escalated), its winner, the winner's p-value against the null of the
    maximum (p; None where the result does not record it: an abandoned tier's rounds and the round that
    ended a tier escalated for power) and whether an acceptance stood (stood: False for an abandoned tier's
    provisional acceptances, which the escalation discarded)."""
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
                            "outcome": "accepted" if st["accepted"] else "rejected", "p": st.get("p_value"),
                            "level": st.get("level"), "stood": True})
                if st["accepted"]:
                    sel.add(st["formulation"])
            break
        prov = att.get("provisional_selection") or []
        reason = str(att.get("reason", ""))
        # The linear adjustment test departing discards the tier's trial ("tier rejected at round k: the check
        # for ..."). An escalation for power keeps its acceptances, whether no candidate was accepted or a
        # relationship test of the remaining candidates departed ("tier rejected at round k: 'X' not accepted
        # under the ... tier, and the check for ..."; selection.greedy).
        restarts = bool(prov) or (reason.startswith("tier rejected") and " not accepted under the " not in reason)
        if restarts:                                  # the linear adjustment test departed: the tier is abandoned
            for i, f in enumerate(prov):
                out.append({"tier": tier, "before": set(prov[:i]), "winner": f, "outcome": "accepted",
                            "p": None, "stood": False})
            esc = att.get("escalation_test") or {}
            out.append({"tier": tier, "before": set(prov), "winner": esc.get("candidate"), "outcome": "escalated",
                        "p": None, "stood": False})
        else:                                         # escalated for power: its accepted steps are carried
            acc = [st["formulation"] for st in traj if st["tier"] == tier and st["accepted"]]
            for i, f in enumerate(acc):
                out.append({"tier": tier, "before": set(acc[:i]), "winner": f, "outcome": "accepted",
                            "p": next((st.get("p_value") for st in traj if st["tier"] == tier
                                       and st["formulation"] == f), None), "stood": True})
            esc = att.get("escalation_test") or {}
            out.append({"tier": tier, "before": set(acc), "winner": esc.get("candidate"),
                        "outcome": "rejected", "p": None, "stood": False})
    return out


def sources_of(answer: dict) -> dict:
    """{formulation: the members it was built from}: R1 from the first member, R2 from all of them, the
    answer's own sources (the composite, the near-copy), and every null from none (it adds nothing given
    anything)."""
    members = list(answer.get("members") or [])
    sources = {"R1": set(members[:1]), "R2": set(members)} if members else {}
    sources.update({f: set([s] if isinstance(s, str) else s) for f, s in (answer.get("sources") or {}).items()})
    sources.update({f: set() for f in answer.get("nulls") or [] if f not in sources})
    return sources


def redundant_acceptances(answer: dict, rs: list[dict]) -> list[dict]:
    """The standing acceptances, in any round, of a formulation that adds nothing given the set selected
    before it: the set already carries all the information, or the formulation is built from formulations
    all already selected (a null from none). The first-sufficient-round criterion counts only the first of
    these kinds, in one round; this counts both, in every round (reported)."""
    sets, sources = _sets(answer), sources_of(answer)
    out = []
    for r in rs:
        if r["outcome"] != "accepted" or not r.get("stood") or r["winner"] is None:
            continue
        if not answer.get("members") or carries_all(r["before"], sets) or (
                r["winner"] in sources and sources[r["winner"]] <= r["before"]):
            out.append(r)
    return out


def recovered_share(final: set, sets: list[set]) -> float:
    """The share of the closest correct set (the one most of whose formulations were selected) that is in
    the final set: 1 when the final set contains a correct set, 2/3 when it holds two of three members."""
    return max(len(s & final) / len(s) for s in sets)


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
                   fw_round=len(r["before"]) + 1, fw_p=r.get("p"), fw_level=r.get("level"))
        if r["outcome"] == "escalated":               # the retest: the next round in a later tier that carries all
            nxt = next((q for q in rs[first + 1:] if q["tier"] != r["tier"] and carries_all(q["before"], sets)),
                       None)
            row.update(retest_tier=nxt and nxt["tier"], retest_outcome=nxt["outcome"] if nxt else "never reached")
    bw = next((b for b in result.get("pooled_backward") or []
               if not b.get("untestable") and carries_all(set(b.get("given") or []), sets)), None)
    if bw is not None:
        row.update(bw_tier=bw.get("tier"), bw_formulation=bw["formulation"],
                   bw_outcome="kept" if not bw.get("removed") else "removed", bw_p=bw.get("p_value"))
    commissions = redundant_acceptances(answer, rs)
    row["any_round_commission"] = ";".join(f"{c['tier']}:{c['winner']}" for c in commissions)
    row["any_round_tiers"] = ";".join(sorted({r["tier"] for r in rs if r.get("stood")}))
    final = set(result.get("pooled_selected") or [])
    row["correct_set"] = any(final == s for s in sets)
    row["recovered"] = recovered_share(final, sets) if answer.get("members") else None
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
        sources = sources_of(answer)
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


def _mean_text(g: pd.DataFrame) -> str:
    r = pd.to_numeric(g.get("recovered"), errors="coerce") if "recovered" in g else pd.Series(dtype=float)
    return f"{r.mean():.2f}" if r.notna().any() else "-"


def record_label(years) -> str:
    """The record length as the reports name it: 'N-year records', or 'the full record' for 0."""
    return f"{int(years)}-year records" if int(years) else "the full record"


def summarize(df: pd.DataFrame, alpha: float = 0.05) -> str:
    """The rates, pooled and by basin, structure and mode: forward commission by tier (with C11's pass rule
    on the linear tier, indicative at these counts), backward commission, and the final sets. One block per
    record length: the lengths are never pooled."""
    if df.empty:
        return "no runs\n"
    return "\n".join(f"Record: {record_label(y)}\n" + _summarize_one(g, alpha)
                      for y, g in df.groupby(df.years.astype(int)))


def _summarize_one(df: pd.DataFrame, alpha: float = 0.05) -> str:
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
    if "any_round_commission" in df:
        lines.append("Any round (reported): runs with a standing acceptance of a formulation that adds nothing "
                     "given the set selected before it")
        for tier in ("linear", "nonlinear", "free-form", "cmi"):
            sub = df[df.any_round_tiers.fillna("").astype(str).str.split(";").apply(lambda t: tier in t)]
            if len(sub):
                hit = sub.any_round_commission.fillna("").astype(str).apply(
                    lambda c: any(x.split(":")[0] == tier for x in c.split(";") if x))
                lines.append(f"  {tier} tier: {rate(sub.assign(h=hit), lambda s: s.h, False)}")
    lines.append(f"Final set correct: {rate(df, lambda s: s.correct_set == True, False)}")
    rec = pd.to_numeric(df.get("recovered"), errors="coerce") if "recovered" in df else pd.Series(dtype=float)
    if rec.notna().any():
        lines.append(f"Share of the correct set recovered (reported; a lower bound on power, since a member whose "
                     f"contribution is below the floor counts as one to find): mean {rec.mean():.3f} over "
                     f"{int(rec.notna().sum())} runs with members")
    miss = df[df.missed.astype(str) != ""]
    if len(miss):
        lines.append("Why the search stopped short (runs with a member missing):")
        for reason, n in miss.stop_reason.value_counts().items():
            lines.append(f"  {reason}: {n}")
    lines.append("")
    lines.append("By basin, structure and mode: runs; first sufficient round's tier and outcome (accepted/rejected/"
                 "escalated/never); backward kept/removed; correct final sets; mean share recovered; members missed")
    for (b, st, m), g in df.groupby(["basin", "structure", "mode"]):
        oc = g.fw_outcome.value_counts()
        tiers = ",".join(sorted(g.fw_tier.dropna().unique()))
        bwk = (g.bw_outcome == "kept").sum() if "bw_outcome" in g else 0
        bwr = (g.bw_outcome == "removed").sum() if "bw_outcome" in g else 0
        lines.append(f"  {b} {st:16s} {m:10s} n={len(g):3d}  {tiers or '-':10s} acc {oc.get('accepted', 0)} "
                     f"rej {oc.get('rejected', 0)} esc {oc.get('escalated', 0)} never {oc.get('never reached', 0)}  "
                     f"bw kept {bwk} removed {bwr}  correct {int(g.correct_set.sum())}/{len(g)}  "
                     f"recovered {_mean_text(g)}  "
                     f"missed {';'.join(sorted(set(';'.join(g.missed.astype(str)).split(';')) - {''})) or '-'}")
    return "\n".join(lines) + "\n"


BASIN_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def null_pvalues(df: pd.DataFrame) -> pd.DataFrame:
    """The p-values of the tests whose null hypothesis holds by construction, one row each: the first
    sufficient round's winner (every remaining formulation adds nothing, and the p-value is against the
    null of the maximum over them) and the backward pass's first formulation tested whose others carry all
    the information. Columns: basin, test (forward, backward), tier, p."""
    rows = []
    for _, r in df.iterrows():
        if r.get("fw_outcome") in ("accepted", "rejected") and pd.notna(r.get("fw_p")):
            rows.append({"basin": r["basin"], "test": "forward", "tier": r["fw_tier"], "p": float(r["fw_p"])})
        if pd.notna(r.get("bw_outcome")) and pd.notna(r.get("bw_p")):
            rows.append({"basin": r["basin"], "test": "backward", "tier": r["bw_tier"], "p": float(r["bw_p"])})
    return pd.DataFrame(rows, columns=["basin", "test", "tier", "p"])


def null_pvalue_figure(df: pd.DataFrame, path: str, alpha: float = 0.05) -> None:
    """The empirical distribution of the null p-values (null_pvalues), one line per basin, against the
    uniform distribution a calibrated test gives (the diagonal), with the tier's level (dashed); panels: test
    (rows) by tier (columns).
    A basin whose line rises above the diagonal at small p rejects true null hypotheses too often."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pv = null_pvalues(df)
    if pv.empty:
        return
    tiers = [t for t in ("linear", "nonlinear", "free-form", "cmi") if t in set(pv.tier)]
    tests = [t for t in ("forward", "backward") if t in set(pv.test)]
    basins = sorted(pv.basin.astype(str).unique())
    colour = dict(zip(basins, BASIN_COLOURS))
    # each tier's level as the runs recorded it (alpha/2 in the linear tier; selection.tiers.tier_level)
    lv = df[["fw_tier", "fw_level"]].dropna() if "fw_level" in df else pd.DataFrame(columns=["fw_tier", "fw_level"])
    levels = {t: float(g.fw_level.median()) for t, g in lv.groupby("fw_tier")}
    fig, axes = plt.subplots(len(tests), len(tiers), figsize=(3.8 * len(tiers), 3.6 * len(tests)), squeeze=False,
                             sharex=True, sharey=True)
    for i, te in enumerate(tests):
        for j, ti in enumerate(tiers):
            ax = axes[i][j]
            ax.plot([0, 1], [0, 1], color="#999999", linewidth=1.0)
            sub = pv[(pv.test == te) & (pv.tier == ti)]
            ax.axvline(levels.get(ti, alpha), color="#999999", linewidth=0.8, linestyle="--")
            for b in basins:
                p = np.sort(sub[sub.basin.astype(str) == b].p.to_numpy())
                if len(p):
                    ax.step(np.r_[0, p, 1], np.r_[0, np.arange(1, len(p) + 1) / len(p), 1], where="post",
                            color=colour[b], linewidth=1.8, label=f"{b} (n={len(p)})")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_title(f"{te}, {ti} tier (n={len(sub)})", fontsize=9, color="#191919")
            ax.grid(True, color="#e6e6e6", linewidth=0.6); ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if len(sub):
                ax.legend(fontsize=7, frameon=False, loc="lower right")
            if i == len(tests) - 1:
                ax.set_xlabel("p-value of a true null hypothesis", fontsize=8, color="#666666")
            if j == 0:
                ax.set_ylabel("Share of tests at or below p", fontsize=8, color="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


STRUCTURE_COLOURS = {"one_informative": "#257de0", "fractional": "#f47230", "composites": "#00b894",
                     "near_copies": "#f2a600", "shared_errors": "#ee7fac"}


def commission_by_recovery(df: pd.DataFrame) -> pd.DataFrame:
    """One row per record length, basin, structure, mode and step with members: runs, the mean share of the correct set
    recovered, and the share of runs with a commission in any round (redundant_acceptances), with its exact
    95% bounds."""
    d = df.copy()
    d["recovered"] = pd.to_numeric(d.get("recovered"), errors="coerce")
    d = d[d.recovered.notna()]
    rows = []
    for (years, b, st, m, step), g in d.groupby(["years", "basin", "structure", "mode", "step"]):
        k = int(g.any_round_commission.fillna("").astype(str).str.len().gt(0).sum())
        lo, hi = _bounds(k, len(g))
        rows.append({"years": years, "basin": b, "structure": st, "mode": m, "step": step, "runs": len(g),
                     "recovered": float(g.recovered.mean()), "commissions": k, "commission_rate": k / len(g),
                     "lower": lo, "upper": hi})
    return pd.DataFrame(rows)


def commission_recovery_figure(df: pd.DataFrame, path: str, alpha: float = 0.05) -> None:
    """Commission rate (any round) against the share of the correct set recovered, one point per basin,
    structure, mode and step (commission_by_recovery), with exact 95% bounds. Colour: structure. Marker:
    mode. A method that buys power with false selections shows commission rising to the right."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    t = commission_by_recovery(df)
    if t.empty:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    marks = {"uncensored": "o", "censored": "s"}
    for (st, m), g in t.groupby(["structure", "mode"]):
        c = STRUCTURE_COLOURS.get(st, "#666666")
        ax.errorbar(g.recovered, g.commission_rate, yerr=[g.commission_rate - g.lower, g.upper - g.commission_rate],
                    fmt="none", ecolor=c, elinewidth=0.8, alpha=0.5)
        ax.scatter(g.recovered, g.commission_rate, marker=marks.get(m, "o"), s=34, c=c, edgecolors="white",
                   linewidths=0.7, zorder=3)
    ax.axhline(alpha, color="#999999", linewidth=0.8, linestyle="--")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(bottom=0)
    ax.set_xlabel("Mean share of the correct set recovered (a lower bound on power)", fontsize=9, color="#666666")
    ax.set_ylabel("Share of runs with a commission in any round", fontsize=9, color="#666666")
    ax.grid(True, color="#e6e6e6", linewidth=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    handles = ([Line2D([], [], marker="o", linestyle="", color=c, label=st.replace("_", " "))
                for st, c in STRUCTURE_COLOURS.items() if st in set(t.structure)]
               + [Line2D([], [], marker=mk, linestyle="", color="#666666", label=m) for m, mk in marks.items()
                  if m in set(t["mode"])]
               + [Line2D([], [], color="#999999", linestyle="--", label=f"alpha = {alpha:g}")])
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="upper left", ncol=2)
    ax.set_title("One point per basin, structure, mode and near-copy step; bars: exact 95% bounds",
                 fontsize=9, color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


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
    commission_by_recovery(df).to_csv(os.path.join(out, "commission_by_recovery.csv"), index=False)
    try:                                              # the figures need matplotlib, absent in the container
        null_pvalue_figure(df, os.path.join(out, "null_pvalues.png"), a.alpha)
        commission_recovery_figure(df, os.path.join(out, "commission_by_recovery.png"), a.alpha)
        print(f"wrote {os.path.join(out, 'null_pvalues.png')} and {os.path.join(out, 'commission_by_recovery.png')}")
    except ImportError:
        print("figures not drawn (matplotlib is not installed here); run the scoring outside the container")


if __name__ == "__main__":
    main()

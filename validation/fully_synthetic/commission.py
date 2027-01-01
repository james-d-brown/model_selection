"""C11's round-level commission scoring on the fully synthetic ensemble.

From the C11 draft (docs_update/methods_C11_redraft.md, G.6 C11, errors of commission, fully synthetic tests):
each null adds nothing given its set by construction: NU given any set, R1 once its member is selected (nulls.py; R2
is tested only in its fixed round, the study's round command, and RF in its round after each search, runs.csv). Rounds are rebuilt from each run's kept result (validation.c11.scoring.rounds, the
existing reconstruction: abandoned tiers' provisional rounds, rounds ended by an escalation for power, the
committed tier's rounds).

  first sufficient round   the first round whose selected set carries all the information (all five members):
                           accepted (a further formulation accepted, with the linear adjustment test keeping the
                           tier: a false selection), rejected, or escalated (the tier was not kept; the retest in
                           the next tier is reported). One test per realization; never reached is counted.
  backward pass            the first formulation tested whose others carry all the information: kept (false) or
                           removed.
  R1 round                 the first round after R1's member is selected while R1 is still a candidate: R1
                           accepted (false), not accepted, or escalated.
  any round (reported)     the standing acceptances, in any round, of a formulation that adds nothing given the
                           set selected before it (validation.c11.scoring.redundant_acceptances).

Passes (draft): for each basin, over the realizations whose scored round is made in the linear tier (the full
pipeline) or, for the nonlinear-tier test, in the oracle search, the exact upper 97.5% bound on the false rate is
below 1.5 alpha. The method's own nonlinear-start search is reported without a pass (outside the claim's condition).
"""
from __future__ import annotations

import gzip
import json


import numpy as np
import pandas as pd

from validation.c11.scoring import _bounds, redundant_acceptances, rounds


def answer_of(con) -> dict:
    """The ensemble's answer in the form the existing round functions read."""
    members = list(con.names[1:])
    return {"members": members, "nulls": ["NU"],
            "sources": {"R1": [con.nulls["r1_member"]], "NU": []}}


def _inaccuracy(result, r, candidate=None):
    """The round's measured inaccuracy of the nonlinear tier's regressions (oracle mode "measure" or "replace"):
    the product of the root-mean-square errors of the candidate's and the observations' feature-map means, times
    sqrt(n), for the given candidate or the largest over the round's candidates; None where not recorded."""
    for st in result.get("pooled_trajectory") or []:
        if st["tier"] == r["tier"] and st["formulation"] == r["winner"]:
            o = (st.get("dependence") or {}).get("oracle")
            if o:
                p = o["product_sqrt_n"]
                return float(p[candidate]) if candidate in p else float(max(p.values()))
    return None


def score_rounds(con, result: dict) -> dict:
    ans = answer_of(con)
    members = set(ans["members"])
    r1m = con.nulls["r1_member"]
    rs = rounds(result)
    row = {"n_rounds": len(rs)}

    def outcome(r, rest, winner_is=None):
        """A round's first test: accepted / rejected / escalated, and the retest after an escalation."""
        out = r["outcome"]
        if winner_is is not None and out == "accepted" and r["winner"] != winner_is:
            out = "rejected"                                   # another formulation was accepted: R1 was not
        ret = None
        if r["outcome"] == "escalated":
            nxt = next((q for q in rest if q["tier"] != r["tier"] and q["before"] >= r["before"]), None)
            ret = (nxt["tier"], ("accepted" if nxt["outcome"] == "accepted" and
                                 (winner_is is None or nxt["winner"] == winner_is) else
                                 "rejected" if nxt["outcome"] != "escalated" else "escalated")) if nxt else (None, "never reached")
        return out, ret

    first = next((i for i, r in enumerate(rs) if members <= r["before"]), None)
    if first is None:
        row.update(fw_tier=None, fw_outcome="never reached")
    else:
        r = rs[first]; out, ret = outcome(r, rs[first + 1:])
        row.update(fw_tier=r["tier"], fw_outcome=out, fw_winner=r["winner"], fw_p=r.get("p"),
                   fw_retest=None if ret is None else f"{ret[0]}:{ret[1]}")
    bw = next((b for b in result.get("pooled_backward") or []
               if not b.get("untestable") and members <= set(b.get("given") or [])), None)
    row.update(bw_tier=bw and bw.get("tier"), bw_formulation=bw and bw["formulation"],
               bw_outcome=None if bw is None else ("kept" if not bw.get("removed") else "removed"))
    k = next((i for i, r in enumerate(rs) if r1m in r["before"] and "R1" not in r["before"]), None)
    if k is None:
        row.update(r1_tier=None, r1_outcome="never reached")
    else:
        r = rs[k]; out, ret = outcome(r, rs[k + 1:], winner_is="R1")
        row.update(r1_tier=r["tier"], r1_outcome=out, r1_winner=r["winner"],
                   r1_retest=None if ret is None else f"{ret[0]}:{ret[1]}")
    if first is not None:
        row["fw_inaccuracy"] = _inaccuracy(result, rs[first])
    if k is not None:
        row["r1_inaccuracy"] = _inaccuracy(result, rs[k], "R1")
    comm = redundant_acceptances(ans, rs)
    row["any_round"] = ";".join(f"{c['tier']}:{c['winner']}" for c in comm)
    row["any_round_n"] = len(comm)
    return row


PASSES = {"linear": ("linear", True), "nonlinear_oracle": ("nonlinear", True), "nonlinear": ("nonlinear", False),
          "cmi_exact": ("cmi", True), "cmi": ("cmi", False)}
"""Each start's scored tier and whether its rate has a pass (draft C11): the full pipeline in the linear tier; the
nonlinear start's oracle search; the free-form start on the ensemble's free-form version. The method's own
nonlinear search and the free-form start on the ensemble itself are reported without a pass."""


def rates(df: pd.DataFrame, alpha: float = 0.05, by=("basin", "mode", "start", "years")) -> pd.DataFrame:
    """Per group: each scored round's false rate with exact bounds, over the realizations whose round was made in
    the start tier (linear for the full pipeline), the counts never reached, and the any-round rate with a
    bootstrap interval over whole realizations."""
    out = []
    for key, g in df.groupby(list(by)):
        row = dict(zip(by, key)); start = row.get("start", "linear")
        tier_of_start, has_pass = PASSES.get(start, (start, False))
        level = alpha                         # the claim's level: a null is accepted at most at alpha (C11)
        for name, false_out in (("fw", "accepted"), ("r1", "accepted"), ("bw", "kept")):
            tier, outc = g[f"{name}_tier"], g[f"{name}_outcome"]
            sel = tier == tier_of_start
            excluded = 0
            if start == "cmi_exact":         # only rounds at which the tier's condition was verified to hold exactly
                exact = (g.get(f"{name}_violation", pd.Series(np.nan, index=g.index)) == 0)
                excluded = int((sel & ~exact).sum())
                sel = sel & exact
            n, kf = int(sel.sum()), int((outc[sel] == false_out).sum())
            lo, hi = _bounds(kf, n) if n else (np.nan, np.nan)
            row.update({f"{name}_n": n, f"{name}_false": kf, f"{name}_rate": kf / n if n else np.nan,
                        f"{name}_upper": hi,
                        f"{name}_pass": (None if not n or not has_pass else bool(hi < 1.5 * level)),
                        f"{name}_never_reached": int((outc == "never reached").sum()) if name != "bw" else
                        int(outc.isna().sum()),
                        f"{name}_other_tier": int((~sel & tier.notna()).sum()) - excluded,
                        f"{name}_not_exact": excluded})
        x = (g["any_round_n"] > 0).to_numpy(float)
        rng = np.random.default_rng(0)
        bs = [rng.choice(x, x.size).mean() for _ in range(2000)] if x.size else [np.nan]
        row.update(any_round_share=x.mean() if x.size else np.nan, any_round_lo=float(np.quantile(bs, 0.025)),
                   any_round_hi=float(np.quantile(bs, 0.975)), level=level)
        out.append(row)
    return pd.DataFrame(out)


def exactness(con, result: dict, years: int, seed: int) -> dict:
    """The free-form version (freeform_exact.py): at each scored round, the largest share of samples whose
    local-permutation partner differs in what a scored candidate depends on; 0 where the tier's condition holds
    exactly. The realization is rebuilt from its seed, with the search's formulations (nulls.ff_search_from); the
    Theiler window is the run's dependence lag."""
    from validation.fully_synthetic import freeform_exact as FF
    from validation.fully_synthetic import nulls as NL
    dates, Qcon, levels = FF.realization(con, years, seed)
    names, Q = NL.ff_search_from(con, dates, Qcon, seed)
    lag = result.get("min_temporal_lag") or 1
    nulls = ["R1", "NU"]
    rs = rounds(result)
    members = set(con.names[1:])
    out = {}
    first = next((r for r in rs if members <= r["before"]), None)
    if first is not None:
        v = FF.violations(con, dates, Q, levels, sorted(first["before"]),
                          [c for c in nulls if c not in first["before"]], lag, names=names)
        out["fw_violation"] = max(v.values()) if v else 0.0
    r1 = next((r for r in rs if con.nulls["r1_member"] in r["before"] and "R1" not in r["before"]), None)
    if r1 is not None:
        out["r1_violation"] = FF.violations(con, dates, Q, levels, sorted(r1["before"]), ["R1"], lag,
                                            names=names)["R1"]
    bw = next((b for b in result.get("pooled_backward") or []
               if not b.get("untestable") and members <= set(b.get("given") or [])), None)
    if bw is not None and bw["formulation"] in nulls:
        out["bw_violation"] = FF.violations(con, dates, Q, levels, sorted(bw["given"]), [bw["formulation"]],
                                            lag, names=names)[bw["formulation"]]
    return out


def load_result(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)

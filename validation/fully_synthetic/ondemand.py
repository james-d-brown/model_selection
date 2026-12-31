"""Known answers on demand and the C11 FS score of a final selection.

Known answers come from the construction only (construction.Construction; answers.py, zero_answers.py). A run's
final selection S is scored as the method decided it (docs/methods.md, G.6 C11, power, shown by curves):
  - each member of S on the scale and floor of the tier whose forward round accepted it, given the other members.
    The backward pass only removes, so a member's backward test, even one moved to a more general tier because the
    linear adjustment test departed for the backward conditioning set, does not change its tier. Below its floor,
    it is a false positive;
  - each formulation outside S on the scale and floor of the tier whose last round declined it, given S. That is
    the tier of its backward test for a formulation the backward pass removed, and otherwise the tier of the last
    forward round that declined every remaining candidate: the committed tier's last round, or, where the
    committed tier ended without declining (the sample-size requirement or too few clusters of events), the last
    round of the latest tier escalated for power. At or above its floor, it is a false negative.
S is a correct end point when there is neither. After an escalation for power, the selection combines tiers.
After an escalation for validity, the abandoned tier's acceptances are discarded and decide nothing here.
Floors: R^2 0.02 in the linear and nonlinear tiers; -0.5 ln(0.98) = 0.0101 nats in the free-form tier.
Sampled answers (the intermittent basin) are refined until their side of the floor is settled (|value - floor|
>= 3 SE) or a cap is reached, which is reported.
Each answer is computed once per (basin, mode, tier, formulation, given set) and cached.
"""
from __future__ import annotations

import json
import os

import numpy as np

FLOOR = {"linear": 0.02, "nonlinear": 0.02, "free_form": -0.5 * np.log(1 - 0.02)}
# Stated tolerances of the deterministic answers (confirmed by refining the integration and by the exact limits:
# workplan, 26 Dec): uncensored free-form closed form; uncensored and censored linear and uncensored nonlinear,
# outer rule converged to 1e-9 and node integration to 2e-8; censored nonlinear, an exact null reproduced to
# 1e-10 and the refinement changing values by under 1e-5; censored free-form, 3.5e-6 from the closed form at the
# uncensored limit (second-order in the rule's size, so refined by doubling it).
TOL = {("uncensored", "linear"): 1e-7, ("censored", "linear"): 1e-7, ("censored", "nonlinear"): 1e-5,
       ("censored", "free_form"): 1e-5}
TIER = {None: "linear", "linear": "linear", "nonlinear": "nonlinear", "cmi": "free_form", "free_form": "free_form"}
CACHE = os.environ.get("FS_ANSWER_CACHE", "answer_cache.json")
_con, _maps, _cmaps, _zb = {}, {}, {}, {}


def _construction(g):
    from validation.fully_synthetic.construction import Construction
    if g not in _con:
        _con[g] = Construction(g)
    return _con[g]


ANSWER_VERSION = "v3"     # v2 (27 Dec): days weighted as the record holds them (answers.DAY_WEIGHT); v3 (28 Dec):
                          # keys carry the construction's and the answer code's fingerprints (fingerprint.py)


def _key(g, mode, tier, c, Z):
    """An answer's cache key: what was asked, the installed construction's content and the answer code, so an
    answer is never reused after either changes (a refit, new zero states, a change to the answer code)."""
    from validation.fully_synthetic import fingerprint as FPR
    return (f"{ANSWER_VERSION}|{FPR.construction_id(g)}|{FPR.answer_code_id()}|{g}|{mode}|{tier}|{c}|"
            f"{','.join(sorted(Z))}")


def stale_entries(cache):
    """The cached answers no current key can reach (another construction, answer code or version)."""
    from validation.fully_synthetic import fingerprint as FPR
    cur = {}
    n = 0
    for k in cache:
        p = k.split("|")
        if len(p) < 4 or p[0] != ANSWER_VERSION:
            n += 1
            continue
        g = p[3]
        if g not in cur:
            cur[g] = (FPR.construction_id(g), FPR.answer_code_id())
        n += (p[1], p[2]) != cur[g]
    return n


def _load():
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    n = stale_entries(cache)
    if n:
        print(f"{CACHE}: {n} of {len(cache)} cached answers are stale (an earlier construction, answer code or "
              f"version) and are not used", flush=True)
    return cache


def _save(cache):
    tmp = CACHE + ".tmp"
    json.dump(cache, open(tmp, "w"), indent=0)
    os.replace(tmp, CACHE)


def compute(g, mode, tier, c, Z, max_draws=29200):
    """The contribution of formulation c given the set Z (names), in the mode and tier. Returns (value, se)."""
    from validation.fully_synthetic import answers as A
    con = _construction(g)
    if c == "N0":                                   # independent of everything: adds nothing given any set, exactly
        return dict(value=0.0, se=0.0, tol=0.0)
    Z = [z for z in Z if z != "N0"]                 # and conditioning on it changes no other answer
    floor = FLOOR[tier]
    if con.kind == "censored":                                     # the intermittent basin: sampled, exact per draw
        from validation.fully_synthetic.zero_answers import ZeroBasin
        if (g, mode) not in _zb:
            _zb[(g, mode)] = ZeroBasin(con, censored=(mode == "censored"))
        zb = _zb[(g, mode)]
        ci, Zi = zb.names.index(c), [zb.names.index(z) for z in Z]
        n, acc = 1460, []
        seed = 0
        while True:
            r = zb.test(ci - 1, [z - 1 for z in Zi], n=n, seed=1000 + seed)
            acc.append(r)
            seed += 1
            N = sum(a["n"] for a in acc)
            v = sum(a[tier] * a["n"] for a in acc) / N
            se = np.sqrt(sum((a[tier + "_se"] * a["n"]) ** 2 for a in acc)) / N
            if not (np.isfinite(v) and np.isfinite(se)):
                raise ValueError(f"{g} {mode} {tier}: {c} given {Z}: a non-finite sampled answer ({v}, se {se})")
            if abs(v - floor) >= 3 * se or N >= max_draws:
                return dict(value=float(v), se=float(se), tol=0.0)
    names = con.series
    ci, Zi = names.index(c), [names.index(z) for z in Z]
    Cd = con.day_corr_all() if con.nulls else con.day_corr()

    def det(refined):
        """(value, tolerance) by the deterministic machinery; refined: the finer settings."""
        if mode == "uncensored":
            if tier == "free_form":
                return float(A.free_form(Cd, 0, ci, Zi)), 0.0          # closed form
            A.set_outer_nodes(480 if refined else 240)
            if g not in _maps:
                _maps[g] = A.construction_maps1(con)
            li, nl = A.linear_nonlinear_exact2(Cd, _maps[g], 0, ci, Zi)
            A.set_outer_nodes(240)
            return float(li if tier == "linear" else nl), TOL["uncensored", "linear"]
        if g not in _cmaps:
            _cmaps[g] = A.censored_maps(con, 0.9, range(365))
        cm = _cmaps[g]
        if tier == "free_form":
            from validation.fully_synthetic import censored_ff
            v = float(np.average([censored_ff.f_free_form_censored(Cd[d], Zi, ci, cm[0][2][d], cm[ci][2][d],
                                                                   n=512 if refined else 256) for d in range(365)],
                                 weights=A.DAY_WEIGHT))
            return v, TOL["censored", "free_form"] / (4 if refined else 1)
        t = np.zeros(4)
        A.set_outer_nodes(480 if refined else 240)
        for d in range(365):
            if tier == "linear":
                t[:3] += A.DAY_WEIGHT[d] * np.asarray(A.linear_censored_day(Cd[d], cm[0][1][d], cm[ci][1][d], 0, ci, Zi))
            else:
                kw = dict(n_mu=128, n_z=192, n_grid=7201) if refined else {}
                t[[1, 3]] += A.DAY_WEIGHT[d] * np.asarray(A.nonlinear_censored_day(Cd[d], cm[0][1][d], cm[ci][1][d], cm[ci][2][d], 0, ci, Zi, **kw))
        A.set_outer_nodes(240)
        if tier == "linear":
            return float(t[0] ** 2 / (t[1] * t[2])), TOL["censored", "linear"]
        return float(1 - t[3] / t[1]), TOL["censored", "nonlinear"] / (4 if refined else 1)

    v, tol = det(False)
    if tol and abs(v - floor) < 3 * tol:                            # near the floor: calculated more finely
        v, tol = det(True)
    return dict(value=v, se=0.0, tol=tol)


def answer(g, mode, tier, c, Z, cache=None):
    own = cache is None
    cache = _load() if own else cache
    k = _key(g, mode, tier, c, Z)
    if k not in cache:
        cache[k] = compute(g, mode, tier, c, list(Z))
        if own:
            _save(cache)
    return cache[k]


def _tier(name):
    """The scorer's tier name for a tier named in a result."""
    if name not in TIER or name is None:
        raise ValueError(f"unknown tier {name!r}")
    return TIER[name]


def scoring_tiers(result: dict, formulations) -> dict:
    """{formulation: {"tier", "role", "how"}} for every formulation, from a run's kept result (see the module
    docstring), plus "_flags": the cases a reader should know about. Raises on an inconsistent result."""
    traj = result.get("pooled_trajectory") or []
    committed = result.get("committed_tier")
    if not committed:
        raise ValueError("the cascade committed no tier")
    final = list(result.get("pooled_selected") or [])
    forward = [st["formulation"] for st in traj if st["accepted"]]
    if result.get("pooled_forward_selected") is not None and list(result["pooled_forward_selected"]) != forward:
        raise ValueError("the forward selection does not match the trajectory's accepted rounds")
    backward = {b["formulation"]: b for b in result.get("pooled_backward") or []}
    removed = [f for f in forward if backward.get(f, {}).get("removed")]
    if backward and set(backward) != set(forward):
        raise ValueError("the backward pass did not test exactly the forward selection")
    if [f for f in forward if f not in removed] != final:
        raise ValueError("the final selection is not the forward selection less the backward pass's removals")
    if len(set(forward)) != len(forward):
        raise ValueError("a formulation was accepted twice")
    unknown = set(forward) - set(formulations)
    if unknown:
        raise ValueError(f"selected formulations not in the construction: {sorted(unknown)}")
    flags = []
    out = {}
    accepted_in = {st["formulation"]: st["tier"] for st in traj if st["accepted"]}
    for f in final:
        b = backward.get(f)
        tested = b is not None and b.get("not_tested_reason") is None and not b.get("untestable")
        tier = accepted_in[f]
        how = ("forward round, kept by its backward test" if tested else
               "forward round, not tested backward" if b is not None else "forward round, no backward pass")
        if tested and b["tier"] != tier:
            flags.append(f"{f}: accepted forward in {tier}, kept by its backward test in {b['tier']}")
        if b is not None and not tested:
            flags.append(f"{f}: kept without a backward test ({b.get('not_tested_reason') or 'untestable'})")
        out[f] = {"tier": _tier(tier), "role": "member", "how": how}
    for f in removed:
        out[f] = {"tier": _tier(backward[f]["tier"]), "role": "outsider", "how": "removed by its backward test"}
    # The last forward round that declined every remaining candidate.
    last = traj[-1] if traj else None
    declined_in, how = None, None
    if last is not None and not last["accepted"]:
        if last["tier"] != committed:
            raise ValueError("the last round declined in a tier other than the committed one")
        declined_in, how = last["tier"], "declined by the committed tier's last round"
    else:
        # the committed tier ended without a declining round: the last round of the latest tier escalated for
        # power, if any (its declining round is not carried into the trajectory)
        for att in reversed(result.get("attempted_tiers") or []):
            if att.get("committed"):
                continue
            reason = str(att.get("reason", ""))
            if not att.get("provisional_selection") and " not accepted under the " in reason:
                declined_in, how = att["tier"], "declined by the last round of a tier escalated for power"
                break
    never = [f for f in formulations if f not in out]
    if never and declined_in is None:
        declined_in, how = committed, "never declined (scored in the committed tier)"
        flags.append(f"{', '.join(never)}: never declined by a round ({result.get('pooled_stopped_reason')})")
    if never and last is not None and not last["accepted"] and last.get("round_candidates"):
        tested = {c["formulation"] for c in last["round_candidates"]}
        if not set(never) <= tested:
            raise ValueError(f"formulations outside the selection were not candidates in the last round: "
                             f"{sorted(set(never) - tested)}")
    for f in never:
        out[f] = {"tier": _tier(declined_in), "role": "outsider", "how": how}
    out["_flags"] = flags
    return out


def tasks_for(g, mode, tiers: dict, selected) -> list[tuple]:
    """The answers a final selection's score needs: (basin, mode, tier, formulation, given set)."""
    sel = sorted(selected)
    return [(g, mode, v["tier"], c, tuple(z for z in sel if z != c)) for c, v in tiers.items() if not c.startswith("_")]


def score_final_set(g, mode, tiers: dict, selected, cache=None):
    """Score one run's final selection against the known answers (see the module docstring). tiers: from
    scoring_tiers."""
    con = _construction(g)
    members = con.series[1:]
    sel = sorted(selected)
    if set(c for c in tiers if not c.startswith("_")) != set(members):
        raise ValueError("the scoring tiers do not cover exactly the construction's formulations")
    own = cache is None
    cache = _load() if own else cache
    out = dict(basin=g, mode=mode, selected=";".join(sel), false_negatives={}, false_positives={}, answers={},
               tiers={c: tiers[c]["tier"] for c in members}, flags=list(tiers.get("_flags", [])))
    unsettled = []
    for c in members:
        tier = tiers[c]["tier"]
        floor = FLOOR[tier]
        if (tiers[c]["role"] == "member") != (c in sel):
            raise ValueError(f"{c}: its role does not match the selection")
        given = [z for z in sel if z != c]
        a = answer(g, mode, tier, c, given, cache)
        out["answers"][c] = a
        if (a["se"] or a.get("tol")) and abs(a["value"] - floor) < 3 * max(a["se"], a.get("tol", 0.0)):
            unsettled.append(c)
        if c in sel and a["value"] < floor:
            out["false_positives"][c] = a["value"]
        if c not in sel and a["value"] >= floor:
            out["false_negatives"][c] = a["value"]
        if own:
            _save(cache)
    out["correct"] = not out["false_negatives"] and not out["false_positives"]
    out["unsettled"] = unsettled
    for c in members:
        out[f"selected_{c}"] = float(c in sel)
    return out


def faithfulness_tasks(g, mode, tiers: dict, selected, first: dict | None = None) -> list[tuple]:
    """For one selection: the pairs of formulations outside it (N0 left out: it adds nothing given any set and
    changes no answer), each on its own tier. With first (answers given the selection, {formulation: value}),
    the second-stage answers of the pairs both below their floors; without it, the first-stage answers."""
    sel = tuple(sorted(selected))
    outs = [c for c, v in tiers.items() if not c.startswith("_") and v["role"] == "outsider" and c != "N0"]
    if first is None:
        return [(g, mode, tiers[c]["tier"], c, sel) for c in outs]
    below = [c for c in outs if first[c] < FLOOR[tiers[c]["tier"]]]
    import itertools
    t = []
    for c1, c2 in itertools.combinations(sorted(below), 2):
        t.append((g, mode, tiers[c1]["tier"], c1, tuple(sorted(sel + (c2,)))))
        t.append((g, mode, tiers[c2]["tier"], c2, tuple(sorted(sel + (c1,)))))
    return t


def faithfulness_pairs(g, mode, tiers: dict, selected, cache) -> list[dict]:
    """The pairs of formulations outside the selection, each below its floor given it, and whether either adds at
    least its floor given the selection and the other (a violation). All answers must be in the cache."""
    sel = tuple(sorted(selected))
    get = lambda t: cache[_key(*t)]["value"]
    first = {t[3]: get(t) for t in faithfulness_tasks(g, mode, tiers, sel)}
    t = faithfulness_tasks(g, mode, tiers, sel, first)
    rows = []
    for k in range(0, len(t), 2):
        a, b = t[k], t[k + 1]
        c1, c2 = a[3], b[3]
        v12, v21 = get(a), get(b)
        viol = v12 >= FLOOR[a[2]] or v21 >= FLOOR[b[2]]
        rows.append(dict(basin=g, mode=mode, selected=";".join(sel), c1=c1, c1_tier=a[2], c2=c2, c2_tier=b[2],
                         c1_given_selection=first[c1], c2_given_selection=first[c2], c1_given_selection_c2=v12,
                         c2_given_selection_c1=v21, violation=bool(viol)))
    return rows


def in_faithfulness_sample(key: str, share: float) -> bool:
    """A stable random sample of selections: a selection is in it when the hash of its key falls below the share,
    so the sample keeps its members as runs are added."""
    import hashlib
    h = int(hashlib.sha256(key.encode()).hexdigest()[:12], 16) / float(16 ** 12)
    return h < share

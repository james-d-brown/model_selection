"""C11 contingency scores for the method and the published comparators (docs/methods.md, G.6 C11 and G.8): every
rule scored the same way on the same realizations.

Each formulation offered in a realization is classified from the construction (validation.c11.structures):

- Commission, a known answer at any record length. A formulation that adds nothing given the other formulations
  selected is null by construction: R1 beside its source (the first member), R2 beside all the members, the
  near-copy beside its original, N0 always, anything in the all-null structure, and in the composites one of the
  composite and its parts once all of them are selected (they form one group with as many slots as parts, so
  selecting all is one commission). The commission rate is commissions over these nulls, selected or not.
- Aids to interpretation, which depend on effect sizes and have no known answer at a finite record: misses
  (members not selected, over the members), substitutions (R1, R2 or the near-copy selected while a source member
  is missing, over the formulations offered outside the members), the correct-set rate (the final set equals a
  correct set; in the composites the composite in place of one part is correct), and the composite in place of
  two or more parts (the composite selected with at most one part).

A selection's true positives are its largest overlap with a correct set, which is the same as membership in a
correct set followed by the duplication screen of the composites' group. Its false positives (commissions plus
substitutions) are the rest of the selection.

The method's own rates are also bracketed by its effect estimates (G.6 C11, difficulty.csv): the upper bracket
leaves out the misses whose estimated effect is below the acceptance floor, and the substitutions standing in
only for such misses; the potential recovery rate also counts as found the misses whose estimated effect is at or
above the floor but which were not significant. The comparators have the strict bracket only.

Within a basin, a rate is the ratio of totals over its realizations. Pooled rates weight the basins equally, with
95% intervals from bootstrap resamples of whole realizations within basins.

Usage: from the comparators' summary (python -m validation c11_comparators --summary), which writes, beside
runs.csv, contingency_realizations.csv, contingency_summary.csv and, where difficulty.csv exists,
contingency_method.csv.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

KEY = ["basin", "seed", "years", "structure", "step"]
PERFORMANCE_RULES = ("margin", "best", "equivalent_q", "equivalent_inv_q")
TOTAL_FLOW = ("one_informative", "composites", "near_copies", "shared_errors")   # G.8, rules 1 and 2
N_BOOT = 2000


def names(cell) -> list:
    """The formulations in a ;-joined cell, in order; a missing cell holds none."""
    return [x for x in str(cell).split(";") if x and x != "nan"] if isinstance(cell, str) else []


def offered(structure: str, members: list, years) -> set:
    """The formulations of a realization (structures.structure): the members, R1 and R2; N0 in the fractional and
    shared-errors structures at record lengths short of the full record; the composite; the near-copy."""
    if structure == "all_null":
        return {"N0a", "N0b", "R1"}
    out = set(members) | {"R1", "R2"}
    if structure in ("fractional", "shared_errors") and years and int(years) > 0:
        out.add("N0")
    if structure == "composites":
        out.add("B")
    if structure == "near_copies" and "S_i" in members:
        out.add("S_i_copy")
    return out


def sources(members: list) -> dict:
    """The members each redundant formulation is built from: R1 the first member, R2 all of them, the near-copy
    its original."""
    return {"R1": {members[0]}, "R2": set(members), "S_i_copy": {"S_i"}} if members else {}


def score(structure: str, members: list, correct_sets: list, kept, years) -> dict:
    """The counts of one realization and rule."""
    kept, mem = set(kept), list(members)
    off = offered(structure, mem, years)
    sets = [set(s) for s in correct_sets] or [set()]
    slots = len(sets[0])
    tp = max(len(kept & s) for s in sets)
    out = {"kept": len(kept), "tp": tp, "fp": len(kept) - tp, "fn": slots - tp, "pos": slots, "neg": len(off) - slots,
           "correct": float(any(kept == s for s in sets))}
    if structure == "all_null":
        out.update(commission=len(kept), nulls=len(off), substitution=0, composite_in_place=0.0)
        return out
    src = sources(mem)
    com = nulls = sub = 0
    for f in off - set(mem) - {"B"}:
        null = f.startswith("N0") or src[f] <= kept - {f}
        if null:
            nulls += 1
            com += f in kept
        elif f in kept:
            sub += 1
    if structure == "composites":                       # the composite and its parts: one group, one slot per part
        g = len(kept & (set(mem) | {"B"}))
        if g >= len(mem):
            nulls += 1
            com += g - len(mem)
    out.update(commission=com, nulls=nulls, substitution=sub,
               composite_in_place=float(structure == "composites" and "B" in kept and len(set(mem) - kept) >= 2))
    if out["commission"] + out["substitution"] != out["fp"]:
        raise AssertionError(f"commissions and substitutions do not add to the false positives: {structure} {kept}")
    return out


def _answers(runs: pd.DataFrame) -> dict:
    first = runs.drop_duplicates(KEY).set_index(KEY)
    return {k: (names(r["members"]), json.loads(r["correct_sets"])) for k, r in first.iterrows()}


def realizations(runs: pd.DataFrame, comparators: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per realization and rule: the method in each mode (rules method_uncensored and method_censored),
    and every comparator row without an error or an exclusion. The performance rules are scored on the
    total-flow structures only (G.8)."""
    runs = runs[runs.error.isna()].copy()
    runs["basin"] = runs.basin.astype(str).str.zfill(8)
    ans = _answers(runs)
    rows = []
    for _, r in runs.iterrows():
        k = tuple(r[c] for c in KEY)
        rows.append({**dict(zip(KEY, k)), "rule": f"method_{r['mode']}",
                     **score(r.structure, *ans[k], names(r.selected), r.years)})
    if comparators is not None and len(comparators):
        c = comparators[comparators.error.isna() & ~comparators.note.astype(str).str.startswith("no set")].copy()
        c["basin"] = c.basin.astype(str).str.zfill(8)
        c = c[~(c.rule.isin(PERFORMANCE_RULES) & ~c.structure.isin(TOTAL_FLOW))]
        for _, r in c.iterrows():
            k = tuple(r[col] for col in KEY)
            if k in ans:
                rows.append({**dict(zip(KEY, k)), "rule": r.rule, **score(r.structure, *ans[k], names(r.kept), r.years)})
    return pd.DataFrame(rows)


def method_brackets(runs: pd.DataFrame, difficulty: pd.DataFrame) -> pd.DataFrame:
    """The method's realizations with the upper and potential brackets' counts (fn_upper, pos_upper,
    substitution_upper, correct_upper, fn_potential), from its effect estimates in difficulty.csv."""
    from validation.c11 import difficulty as D
    d = D._usable(difficulty)
    runs = runs[runs.error.isna()].copy()
    runs["basin"] = runs.basin.astype(str).str.zfill(8)
    ans = _answers(runs)
    key = KEY + ["mode"]
    by = {k: g for k, g in d.groupby(key)}
    rows = []
    for _, r in runs.iterrows():
        k = tuple(r[c] for c in KEY)
        mem, sets = ans[k]
        kept = set(names(r.selected))
        base = score(r.structure, mem, sets, kept, r.years)
        g = by.get(tuple(r[c] for c in key))
        miss = g[g.outcome == "missed"] if g is not None else g
        immaterial = set(miss[miss.material == "no"].member) if g is not None else set()
        addressable = (set(miss[(miss.reason == "not significant") & (miss.effect >= miss.floor)].member) - immaterial
                       if g is not None else set())
        src = sources(mem)
        rescued = [f for f in kept if f in src and not src[f] <= kept and (src[f] - kept) <= immaterial]
        fn_u = base["fn"] - len(immaterial)
        out = {**dict(zip(KEY, k)), "mode": r["mode"], **base, "fn_upper": fn_u, "pos_upper": base["pos"] - len(immaterial),
               "substitution_upper": base["substitution"] - len(rescued),
               "correct_upper": float(base["fp"] - len(rescued) == 0 and fn_u == 0),
               "fn_potential": fn_u - len(addressable)}
        if min(fn_u, out["substitution_upper"], out["fn_potential"]) < 0:
            raise AssertionError(f"a negative bracket count: {k}")
        rows.append(out)
    return pd.DataFrame(rows)


def design(t: pd.DataFrame) -> pd.Series:
    """The structure, with the near-copies' two copy errors as separate designs."""
    from validation.c11.structures import NEAR_COPY_FRACTIONS
    lab = {i: f"near_copies, copy {f:g}x" for i, f in enumerate(NEAR_COPY_FRACTIONS)}
    return pd.Series(np.where(t.structure == "near_copies", t.step.map(lab), t.structure), index=t.index)


RATES = {  # name: (numerator, denominator or None for a share of realizations)
    "commission_rate": ("commission", "nulls"), "share_with_commission": ("any_commission", None),
    "correct_set": ("correct", None), "miss_rate": ("fn", "pos"), "substitution_rate": ("substitution", "neg"),
    "composite_in_place": ("composite_in_place", None)}
BRACKET_RATES = {
    "correct_set_lower": ("correct", None), "correct_set_upper": ("correct_upper", None),
    "substitution_rate_lower": ("substitution", "neg"), "substitution_rate_upper": ("substitution_upper", "neg"),
    "miss_rate_lower": ("fn", "pos"), "miss_rate_upper": ("fn_upper", "pos_upper"),
    "miss_rate_potential": ("fn_potential", "pos_upper")}


def _ratio(x, y):
    return x.sum() / y.sum() if y.sum() > 0 else np.nan


def rates(t: pd.DataFrame, spec: dict, by: list, rng=None, n_boot: int = N_BOOT) -> pd.DataFrame:
    """For each group of `by` and each basin, and pooled ('all' basins, equal weight per basin, over the basins
    where the rate is defined): each rate of `spec`, with a 95% bootstrap interval for the pooled rate."""
    rng = rng or np.random.default_rng(0)
    t = t.assign(design=design(t), any_commission=(t.get("commission", 0) > 0).astype(float))
    out = []
    for keys, g in t.groupby(by):
        keys = keys if isinstance(keys, tuple) else (keys,)
        per = {b: h for b, h in g.groupby("basin")}
        for b, h in per.items():
            row = {**dict(zip(by, keys)), "basin": b, "realizations": len(h)}
            for name, (num, den) in spec.items():
                row[name] = _ratio(h[num], h[den] if den else pd.Series(np.ones(len(h))))
            out.append(row)
        row = {**dict(zip(by, keys)), "basin": "all", "realizations": len(g)}
        for name, (num, den) in spec.items():
            est, boots = [], []
            for h in per.values():
                x = h[num].to_numpy(float)
                y = h[den].to_numpy(float) if den else np.ones(len(h))
                if y.sum() == 0:
                    continue
                est.append(x.sum() / y.sum())
                i = rng.integers(0, len(h), (n_boot, len(h)))
                with np.errstate(invalid="ignore", divide="ignore"):
                    boots.append(x[i].sum(1) / y[i].sum(1))
            if est:
                pooled = np.nanmean(np.vstack(boots), axis=0)
                row[name] = float(np.mean(est))
                row[f"{name}_lo"], row[f"{name}_hi"] = (float(v) for v in np.nanpercentile(pooled, [2.5, 97.5]))
                row[f"{name}_basins"] = len(est)
            else:
                row[name] = np.nan
        out.append(row)
    return pd.DataFrame(out)


def write(root_c11: str, runs: pd.DataFrame, comparators: pd.DataFrame | None, difficulty: pd.DataFrame | None):
    """Write the contingency files beside runs.csv (module docstring); returns their paths."""
    import os
    paths = []
    t = realizations(runs, comparators)
    p = os.path.join(root_c11, "contingency_realizations.csv")
    t.to_csv(p, index=False)
    paths.append(p)
    p = os.path.join(root_c11, "contingency_summary.csv")
    rates(t, RATES, ["years", "design", "rule"]).to_csv(p, index=False)
    paths.append(p)
    if difficulty is not None and len(difficulty):
        m = method_brackets(runs, difficulty)
        p = os.path.join(root_c11, "contingency_method.csv")
        rates(m, BRACKET_RATES, ["years", "design", "mode"]).to_csv(p, index=False)
        paths.append(p)
    return paths

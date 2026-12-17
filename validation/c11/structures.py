"""C11's structures on the semi-synthetic basins (Appendix G, G.5.2 Structures for the search, and G.6, C11;
first designed as the old C7, scratchpad validation/c7_design.md). The answer of every structure is a set fixed
by how its formulations are built:

- a specialist carries the true version of one routed component of SAC-SMA's flow (surface runoff: surface,
  direct and impervious-area runoff, the truth's "fast" column; interflow, most of the quickflow; or baseflow) with
  persistent multiplicative error (with its component's correlogram, validation.persistence), and takes its other two components from its own degraded rerun of the
  model (each specialist from a different rerun, so that their errors are independent except where an
  error is shared on purpose);
- every other formulation is an exact function of the members (a blend) or a function of them times noise
  drawn independently of everything (truth._null), or carries nothing about the observations (all null).

The members are therefore sufficient (every non-member is independent of the observations given them),
whatever the tier and on any scale. Each specialist carries information that no other formulation carries
(its true component), so each member adds information given the others. How much it adds is not
calculable: its other components pass through the model. Following Appendix G (What the tests cannot
show), these structures test only what needs no amount: false selections, substitutes and the rate of a
correct final set, with misses reported. The amounts are tested on the fully synthetic series. Nothing
here uses the selection pipeline.

structure(b, seed, name, ...) -> (BasinData, answer), answer = {"members": [...], "equivalent": [[...], ...],
"exchangeable": {...}, "nulls": [...]}; check_construction(...) verifies the provenance claims numerically.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from validation import truth as T

STRUCTURES = ("one_informative", "fractional", "composites", "near_copies", "shared_errors", "all_null")
SPECIALIST_SD = {"fast": 0.15, "inter": 0.30, "base": 0.20}
"""Fallback error sizes (log sd), used only for a basin without measured model errors."""


def measured_errors(gauge: str) -> dict:
    """The basin's measured model errors (c11/data/model_errors.csv, from scripts/validation/synthetic/model_errors.py): each
    specialist's error size from its analogue (surface runoff: F1, the rerun whose fast flow the interflow
    specialist carries; interflow: PT; baseflow: F2T), and the shared error between independent reruns (F1
    and F3). Only the sizes: each error's persistence is its component's own (validation.persistence)."""
    import os
    path = os.path.join(os.path.dirname(__file__), "data", "model_errors.csv")
    row = pd.read_csv(path, dtype={"gauge": str}).set_index("gauge").loc[gauge]
    return {"sd": {"fast": row.F1_sd, "inter": row.PT_sd, "base": row.F2T_sd},
            "shared_sd": row.shared_sd_F1_F3}
SHARED_SD = 0.2
"""The shared error's log sd in the shared-errors structure (placeholder, as above)."""
NEAR_COPY_FRACTIONS = (0.05, 0.1, 0.25, 0.5, 1.0)
"""C5's five steps on the semi-synthetic basins: the near-copy's own error (log sd) as these fractions of
S_i's own error size, from almost identical to as noisy again (construction parameters; the steps'
amounts are not calculable here, so the steps against the floor are tested on the fully synthetic series)."""




def _rerun_storm(b, rng):
    """A degraded rerun: storm timing and amplitude errors drawn for this rerun alone."""
    p = T._storm_precip(b, rng, hours=T.TIMING_HOURS)
    return b.rerun(None, b.forcing.assign(prcp=p))


def specialists(b, rng, sd=None, shared_sd=0.0):
    """The three specialists and their bare true components with error. Each specialist's degraded parts
    come from its own rerun. Each own error has its component's correlogram (validation.persistence) and the
    analogue's size. shared_sd > 0 multiplies every specialist's own error by a common persistent lognormal
    factor with total flow's correlogram (the shared-errors structure)."""
    from validation import persistence as PER
    per = PER.of(b)
    sd = {**SPECIALIST_SD, **(sd or {})}
    n = len(b.dates)
    tr = b.truth
    common = per.lognormal(rng, "flow", shared_sd) if shared_sd > 0 else np.ones(n)
    err = {c: (per.lognormal(rng, c, sd[c]) if per.r[c] is not None else np.ones(n)) * common
           for c in ("fast", "inter", "base")}
    true = {"fast": tr.fast.to_numpy(), "inter": tr.inter.to_numpy(), "base": tr.base.to_numpy()}
    comp = {c: true[c] * err[c] for c in true}
    reruns = {c: _rerun_storm(b, rng) for c in ("fast", "inter", "base")}   # (fast, inter, base) each
    idx = {"fast": 0, "inter": 1, "base": 2}
    spec, degraded = {}, {}
    for c in ("fast", "inter", "base"):
        parts = list(reruns[c])
        degraded[c] = sum(parts) - parts[idx[c]]                 # the rerun's other two components
        parts[idx[c]] = comp[c]
        spec[c] = parts[0] + parts[1] + parts[2]
    return spec, comp, degraded


def structure(b, seed, name, years=None, step=0, sizes=None):
    """(BasinData, answer) of one C11 structure (module docstring). sizes: {"sd", "shared_sd",
    "drop", "near_copy_sd"} (choose_sizes); by default the basin's measured errors, nothing dropped. A dropped
    specialist (a component that is zero on every day of the record) is left out of the structure."""
    if sizes is None:
        try:
            sizes = {**measured_errors(b.gauge), "drop": []}
        except (FileNotFoundError, KeyError):
            sizes = {"sd": dict(SPECIALIST_SD), "shared_sd": SHARED_SD, "drop": []}
    from model_selection.io.basin import BasinData
    rng = np.random.default_rng(seed)
    n = len(b.dates)
    obs, _ = T.rating_error(b.truth.flow.to_numpy(), b.dates, b.observed, rng)
    from validation import persistence as PER
    per = PER.of(b)
    forms, ans = {}, {"members": [], "equivalent": [], "exchangeable": {}, "nulls": []}
    if name == "one_informative":
        spec, _, deg = specialists(b, rng, sd=sizes["sd"])
        forms["S_i"] = spec["inter"]
        ans["_degraded"] = {"S_i": deg["inter"]}
        ans["members"] = ["S_i"]
    elif name == "fractional":
        _, comp, _ = specialists(b, rng, sd=sizes["sd"])
        cn = {"fast": "C_s", "inter": "C_i", "base": "C_b"}
        keep_f = [c for c in ("fast", "inter", "base") if c not in sizes.get("drop_fractional", [])]
        forms.update({cn[c]: comp[c] for c in keep_f})
        ans["members"] = [cn[c] for c in keep_f]
    elif name in ("composites", "near_copies", "shared_errors"):
        spec, _, deg = specialists(b, rng, sd=sizes["sd"],
                                   shared_sd=sizes["shared_sd"] if name == "shared_errors" else 0.0)
        names = {"fast": "S_s", "inter": "S_i", "base": "S_b"}
        keep_c = [c for c in ("fast", "inter", "base") if c not in sizes["drop"]]
        forms.update({names[c]: spec[c] for c in keep_c})
        ans["_degraded"] = {names[c]: deg[c] for c in keep_c}
        ans["members"] = [names[c] for c in keep_c]
        ans["_shared"] = name == "shared_errors"
        if name == "composites":
            mem = ans["members"]
            forms["B"] = sum(forms[x] for x in mem) / len(mem)                     # a multi-model mean
            # B adds nothing given all the members (a function of them, on any scale), and with all but one
            # it determines the last
            ans["sources"] = {"B": mem}
            ans["equivalent"] = [mem] + [[("B" if y == x else y) for y in mem] for x in mem]
        if name == "near_copies" and "S_i" in forms:
            if not sizes.get("near_copy_sd"):
                raise ValueError("no near-copy sizes: run the study's setup step (structures.choose_sizes)")
            copy_sd = sizes["near_copy_sd"][step]
            # the copy's error is an error in a total flow, so it persists as total flow does
            forms["S_i_copy"] = spec["inter"] * per.lognormal(rng, "flow", copy_sd)
            ans["sources"] = {"S_i_copy": "S_i"}          # the copy adds nothing given the original
            ans["copy_sd"] = copy_sd
    elif name != "all_null":
        raise ValueError(f"unknown structure {name!r}; one of {STRUCTURES}")
    # redundant formulations: functions of the members times independent noise
    members = [forms[m] for m in ans["members"]]
    if members:
        forms["R1"] = T._null(rng, members[0], per)
        # R2: the members' mean (a noisy ensemble mean) times independent noise, a null given the members
        level2 = sum(members) / len(members)
        forms["R2"] = T._null(rng, level2, per)
        ans["nulls"] = ["R1", "R2"]
        # the level's median over the whole record, which truth.skewed_noise scales by
        ans["_noise_median"] = {k: float(np.median(g[g > 0])) for k, g in (("R1", members[0]), ("R2", level2))}
    else:                  # all null: the model on weather from outside the record (N0), twice, and one times noise
        full, _ = T.complete_water_years(b.dates)
        record = (full[-years], full[-1]) if years else (full[0], full[-1])
        n0a, n0b = T.n0_series(b, rng, record), T.n0_series(b, rng, record)
        forms["N0a"], forms["N0b"] = n0a, n0b
        forms["R1"] = T._null(rng, np.nan_to_num(n0a, nan=0.0), per)
        ans["nulls"] = ["N0a", "N0b", "R1"]
    # the record: the last `years` complete water years (the whole record of complete years when None)
    full, _ = T.complete_water_years(b.dates)
    first = full[-years] if years else full[0]
    keep = (b.dates >= pd.Timestamp(f"{first - 1}-10-01")) & (b.dates <= pd.Timestamp(f"{full[-1]}-09-30"))
    s_ = lambda v: pd.Series(np.clip(v, 0.0, None), index=b.dates)[keep]
    data = BasinData(gage=f"{b.gauge}_{name}_r{seed}", formulations={k: s_(v) for k, v in forms.items()},
                     obs=pd.Series(obs, index=b.dates)[keep])
    ans["_degraded"] = {k: v[keep] for k, v in ans.get("_degraded", {}).items()}
    ans["_sizes"] = sizes
    return data, ans


def check_construction(data, ans, truth_flow, efold_days):
    """Numerical checks of the provenance claims, from the construction alone. A redundant formulation is
    a function of the members times noise whose distribution may depend on that function (truth._null:
    its skewness rises with the level) but on nothing else, so it is independent of the observations given
    the members. Checked: the noise (the formulation divided by the function it was built from) is
    uncorrelated with the observation error (observations divided by the true flow), with a standard error
    allowing for persistence, 1 / sqrt(days / (2 efold)); and the blend equals the members' mean."""
    f = {k: v.to_numpy() for k, v in data.formulations.items()}
    o = data.obs.to_numpy()
    q = truth_flow
    members = [f[m] for m in ans["members"]]
    out = {}
    if members:
        base = {"R1": members[0], "R2": sum(members) / len(members)}
        err = o / np.where(q > 0, q, np.nan)
        cors = []
        for k in ("R1", "R2"):
            z = f[k] / np.where(base[k] > 0, base[k], np.nan)
            ok = np.isfinite(z) & np.isfinite(err)
            # both may depend on the flow level (the noise's skewness rises with its function; the gauge's
            # error varies with flow), so each is centred within 20 equal-count bins of that function and of
            # the true flow before they are correlated: what must vanish is dependence beyond the level
            # the noise's underlying Gaussian draw, recovered exactly from its level-dependent gamma marginal
            # (truth.skewed_noise): the draw itself must be independent of the observation error
            from scipy.stats import gamma as gamma_dist, norm
            lev = base[k]
            rel = lev / ans["_noise_median"][k]
            shape = 1.5 + 6.5 / (1.0 + rel)
            g_draw = norm.ppf(np.clip(gamma_dist.cdf(z * shape, shape), 1e-12, 1 - 1e-12))
            ok = ok & np.isfinite(g_draw)
            cors.append(np.corrcoef(g_draw[ok], np.log(err[ok]))[0, 1])
        out["noise vs observation error (R1, R2)"] = [round(float(c), 4) for c in cors]
        out["standard error allowing for persistence"] = round(float(1 / np.sqrt(len(o) / (2 * efold_days))), 4)
    if "B" in f:
        out["blend equals the members' mean"] = bool(np.allclose(f["B"], sum(members) / len(members)))
    return out


def choose_sizes(b, seed=0, years=None):
    """Error sizes and members for the basin, from the construction alone. Every specialist keeps its
    measured error size (realistic difficulty) and is a member wherever its true component flows in the
    record (a component that is zero on every day carries nothing and is left out). The near-copy's own
    error at each of C5's steps is NEAR_COPY_FRACTIONS times S_i's error size. Returns the sizes (with
    "drop", "drop_fractional" and "near_copy_sd") and an empty dict (no amounts are calculable here)."""
    base = measured_errors(b.gauge)
    tr = b.truth
    zero = [c for c in ("fast", "inter", "base") if not np.any(tr[c].to_numpy() > 0)]
    sizes = {**base, "sd": dict(base["sd"]), "drop": list(zero), "drop_fractional": list(zero),
             "near_copy_sd": [float(f * base["sd"]["inter"]) for f in NEAR_COPY_FRACTIONS]}
    return sizes, {}

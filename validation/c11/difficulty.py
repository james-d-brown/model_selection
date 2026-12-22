"""Why a C11 semi-synthetic member was selected or missed, in the method's own terms: a diagnostic, not an
independent check. For every member of every run it reports what the tier that decided saw: the member's
effect size (the bias-corrected effect the acceptance test compares with the floor), its p-value (against
the null of the maximum over the candidates tested in that round), the effective sample size (the number of
independent samples whose null matches the linear tier's resampled null; statistics.power) and the other
quantities of that test that bear on its power: the number of candidates tested, the number of blocks of
the resampling and the formulations conditioned on. All of them are the pipeline's own numbers, computed by
its own code, so the figure shows which of the method's own limits each miss met (an effect below the
acceptance floor, few effective samples, or neither), not whether the member was detectable in fact.

- A selected member: the round that accepted it, read from the run's trajectory.
- A missed or substituted member that was the stopping round's winner: that round, read likewise.
- Any other missed or substituted member was never a winner, so the run did not compute its effect size.
  One more round is run, with the pipeline's own greedy forward selection in the committed tier, on the
  sample the pipeline prepares for that tier, conditioned on the run's selection (the accepted steps of its
  trajectory, in order) and with the member as the round's winner (greedy's `forced`, the harness's hook for
  known-answer constructions). The round tests every remaining candidate, as the run's stopping round did,
  so the p-value is against the same maximum; the effect and the effective sample size are the member's own.
  The round's draws come from their own stream, so it is a fresh draw of the same test, not a replay.

The diagnostic is a step after the runs. `python -m validation c11_difficulty` writes the rows of every run
in runs.csv to difficulty.csv beside it. A run's
realization comes from the series the harness kept beside its JSON file (save_series; kept only when an
extra round is needed) or, for runs without them, is rebuilt (structures.structure reproduces it exactly,
by running the model). The harness can also compute the rows within each run, with the c11 step's
--difficulty (off by default); it then keeps them in the run's JSON file ("difficulty"), and this step reads
them from there.
By default the step reads only what the runs computed (the accepted members and the stopping round's
winner) and runs no model and no test. Members that no round tested are listed as "not computed" and
counted in the figure. --extra-rounds also runs their extra rounds (costly) and keeps each run's rows in
its JSON file ("difficulty", where the harness's in-run option keeps them; write_result), so that every
later run of the step reads them from there.
`--plot` writes, from difficulty.csv, one figure per structure (difficulty_<structure>.png; figures) and a
table of counts (difficulty_summary.csv; summary). A member is selected, missed, or not selected because a
formulation of an equally correct set carries its information ("substituted" in difficulty.csv: the
composite B in its place, a correct selection; the composites are the only structure with such sets).
"""
from __future__ import annotations

import gzip
import json
import os

import numpy as np
import pandas as pd

COLUMNS = ["basin", "seed", "years", "mode", "structure", "step", "member", "outcome", "source", "material", "tier",
           "effect", "p_value", "level", "effective_sample_size", "n_candidates_tested", "n_blocks",
           "given", "floor", "error", "trace"]
KEY = ["basin", "seed", "years", "mode", "structure", "step"]
SHOWN_FROM = 1e-4                    # the figures' smallest effect size (log axis); smaller and negative shown there


def outcome(member, final, missed):
    return "selected" if member in final else ("missed" if member in missed else "substituted")


def step_values(st, given):
    """The diagnostic's fields from one step of a trajectory (a dict as pooled_result_to_dict writes it)."""
    dep = st.get("dependence") or {}
    return {"tier": st.get("tier"), "effect": st.get("effect"), "p_value": st.get("p_value"), "level": st.get("level"),
            "effective_sample_size": st.get("effective_sample_size"),
            "n_candidates_tested": st.get("n_candidates_tested"), "n_blocks": dep.get("n_blocks"),
            "given": ";".join(given)}


def read_steps(result, members):
    """{member: (source, values)} for the members the run's trajectory already covers, and the run's
    selection at its stopping round (accepted steps, in order). source: "accepted" or "stopping winner"."""
    steps = result.get("pooled_trajectory") or []
    accepted = [st["formulation"] for st in steps if st.get("accepted")]
    out = {}
    for i, st in enumerate(steps):
        m = st["formulation"]
        if m not in members:
            continue
        given = [s["formulation"] for s in steps[:i] if s.get("accepted")]
        if st.get("accepted"):
            out[m] = ("accepted", step_values(st, given))
        elif i == len(steps) - 1:
            out[m] = ("stopping winner", step_values(st, given))
    # runs that record every candidate of the stopping round (SelectionStep.round_candidates)
    if steps and not steps[-1].get("accepted"):
        stop = steps[-1]
        for c in stop.get("round_candidates") or []:
            m = c["formulation"]
            if m in members and m not in out:
                out[m] = ("stopping round", {**step_values(stop, accepted), "effect": c.get("effect"),
                                             "p_value": c.get("p_value"),
                                             "effective_sample_size": c.get("effective_sample_size")})
    return out, accepted


def materiality(source, vals, stop, floor):
    """Whether, by the method's own estimate, a member's contribution reaches the acceptance floor given
    the selection at the round that decided it: "yes", "no" or "unknown". Accepted members: yes. A member
    with an effect recorded: its effect against the floor. A member of the stopping round without one: the
    round's winner has the largest effect among the significant candidates, or among all of them when none
    is significant (methods.md, Acceptance test). So when the winner was not significant and its effect was
    below the floor, every other candidate's effect was too ("no"); otherwise the member's effect is not
    bounded below the floor ("unknown")."""
    if source == "accepted":
        return "yes"
    e = vals.get("effect")
    if e is not None and not pd.isna(e) and floor is not None:
        return "yes" if float(e) >= float(floor) else "no"
    if stop is None or floor is None or stop.get("effect") is None or stop.get("p_value") is None:
        return "unknown"
    if stop["p_value"] >= (stop.get("level") or 0) and stop["effect"] < floor:
        return "no"
    return "unknown"


def needs_extra_round(result, members):
    """True when a member is neither accepted nor the stopping round's winner (read_steps)."""
    known, _ = read_steps(result, list(members))
    return any(m not in known for m in members)


def series_path(json_path):
    return json_path[:-len(".json.gz")] + ".series.npz"


def save_series(data, path):
    """The realization's observations and formulations, exactly (float64), compressed."""
    np.savez_compressed(path, gage=np.array(data.gage), dates=data.obs.index.to_numpy().astype("datetime64[D]"),
                        names=np.array(list(data.formulations)), obs=data.obs.to_numpy(),
                        forms=np.vstack([v.to_numpy() for v in data.formulations.values()]))


def load_series(path):
    from model_selection.io.basin import BasinData
    with np.load(path, allow_pickle=False) as z:
        idx = pd.DatetimeIndex(z["dates"].astype("datetime64[ns]"))
        forms = {str(n): pd.Series(v, index=idx) for n, v in zip(z["names"], z["forms"])}
        return BasinData(gage=str(z["gage"]), formulations=forms, obs=pd.Series(z["obs"], index=idx))


def prepared(data, mode, seed, threads=1):
    """(sample, tiers) exactly as the harness's run_pooled_analysis builds them for `data` (semi_synthetic.config),
    stopped before selection: the pathway's own preparation and the stage's own cascade."""
    import model_selection.pipeline.pooled.pathway as pathway
    from model_selection.preprocessing.censoring import Censoring
    from model_selection.selection.tiers import build_cascade
    from validation.c11.semi_synthetic import config

    class _Stop(Exception):
        pass
    seen = {}

    def grab(sample, selection, adequacy, multivariate, rng, tier_samples=None, **kw):
        seen.update(sample=sample, selection=selection, adequacy=adequacy, multivariate=multivariate,
                    tiers=tier_samples or {})
        raise _Stop
    real = pathway.run_selection_stage
    pathway.run_selection_stage = grab
    try:
        pathway.run_pooled_analysis(data, config(seed, threads), censoring=Censoring(0.9) if mode == "censored" else None)
    except _Stop:
        pass
    finally:
        pathway.run_selection_stage = real
    from model_selection.parallel import set_workers
    from model_selection.statistics.regression.kernel_residuals import set_low_rank
    cfg = seen["selection"]
    set_workers(cfg.n_jobs)
    set_low_rank(cfg.nonlinear_rank)
    tiers = build_cascade(cfg, seen["adequacy"], seen["multivariate"], seen["tiers"])
    return seen["sample"], tiers, cfg


def extra_round(sample, tiers, cfg, tier_name, selected, member, rng):
    """The member's step in one more round of the tier's forward selection after `selected` (module
    docstring), as a dict of the diagnostic's fields."""
    from dataclasses import asdict
    from model_selection.selection.greedy import SelectionStep, greedy_forward_selection
    tier = next(t for t in tiers if t.name == tier_name)
    carried = [SelectionStep(formulation=f, association=0.0, p_value=0.0, accepted=True, n_selected_before=i,
                             n_candidates_tested=0, dependence_lag=0, tier=tier_name) for i, f in enumerate(selected)]
    res = greedy_forward_selection(tier.sample or sample, tier, n_permutations=cfg.resolved_n_permutations,
                                   alpha=cfg.alpha, rng=rng, min_samples_per_dimension=cfg.min_samples_per_dimension,
                                   carried_steps=carried, forced=[member], max_selected=len(selected) + 1,
                                   information_checks=False)
    st = res.trajectory[-1]
    if st.formulation != member or len(res.trajectory) != len(selected) + 1:
        raise RuntimeError(f"no round tested {member}: {res.stopped_reason}")
    return step_values(asdict(st), selected)


def member_rows(result, ans, final, missed, data, mode, seed, threads=1, extra=True):
    """[{member, outcome, source, ...}] for every member of one run (module docstring). result: the run's
    pooled_result_to_dict; final, missed: its final set and missed members (semi_synthetic.score). extra:
    run the extra round for members the trajectory does not cover; otherwise they are listed with source
    "not computed" and no values."""
    members = list(ans["members"])
    floor = result.get("adequacy_floor")
    known, selected = read_steps(result, members)
    tier = result.get("committed_tier")
    rows, need = [], [m for m in members if m not in known]
    if need and not extra:
        known.update({m: ("not computed", {}) for m in need})
        need = []
    if need and tier is None:
        known.update({m: ("not computed", {"error": "the pipeline committed to no tier"}) for m in need})
        need = []
    if need:
        sample, tiers, cfg = prepared(data, mode, seed, threads)
        for k, m in enumerate(need):
            try:
                rng = np.random.default_rng([int(seed), 7919, k])
                known[m] = ("extra round", extra_round(sample, tiers, cfg, tier, selected, m, rng))
            except Exception as e:                      # recorded; the other members go on
                import traceback
                known[m] = ("extra round", {"error": repr(e), "trace": traceback.format_exc()[-800:]})
    steps = result.get("pooled_trajectory") or []
    stop = steps[-1] if steps and not steps[-1].get("accepted") else None
    for m in members:
        source, vals = known[m]
        rows.append({"member": m, "outcome": outcome(m, final, missed), "source": source, "floor": floor,
                     "material": materiality(source, vals, stop, floor), **vals})
    return rows


def _split(x):
    return set(x.split(";")) if isinstance(x, str) and x else set()


def write_result(path, content):
    """Replace a run's JSON file safely: write a temporary file beside it, then rename it over the original,
    so that an interrupted write leaves the original intact."""
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(content, fh, default=str)
    os.replace(tmp, path)


def task(t):
    """Batch task (model_selection.batch), t = (basin, rows, opts): every run of one basin. A run's rows come
    from its JSON file when the harness wrote them there, otherwise they are computed here."""
    from validation.c11.structures import structure
    from validation.truth import Basin
    basin, rows, opts = t
    b, out = None, []
    sizes = json.loads(opts["sizes"][basin])
    for r in rows:
        key = {k: r[k] for k in KEY}
        try:
            path = f"{opts['keep']}/{basin}/s{r['seed']}_y{r['years']}_{r['mode']}_{r['structure']}_{r['step']}.json.gz"
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                saved = json.load(fh)
            if saved.get("difficulty") is not None:
                out.extend({**key, **x} for x in saved["difficulty"])
                continue
            ans = saved["answer"]
            extra = bool(opts.get("extra_rounds"))
            if not extra or not needs_extra_round(saved["result"], ans["members"]):
                data = None                                 # every member is read from the trajectory
            elif os.path.exists(series_path(path)):
                data = load_series(series_path(path))
            else:
                b = b or Basin(opts["exe"], opts["runs"], opts["daily"], basin)
                data, _ = structure(b, int(r["seed"]), r["structure"], years=int(r["years"]), step=int(r["step"]),
                                    sizes=sizes)
            got = member_rows(saved["result"], ans, _split(r["selected"]), _split(r["missed"]), data, r["mode"],
                              int(r["seed"]), opts.get("threads", 1), extra=extra)
            if data is not None and not any(x.get("error") for x in got):
                # extra rounds were run: keep the rows in the run's JSON file, where the harness's in-run
                # option keeps them, so that later steps read them instead of running the rounds again
                write_result(path, {**saved, "difficulty": got})
            out.extend({**key, **x} for x in got)
        except Exception as e:                              # recorded, the other runs go on
            import traceback
            out.append({**key, "error": repr(e), "trace": traceback.format_exc()[-800:]})
    return out


CAPTION = ("The effective sample size does not account for how a contribution is distributed in time. Where it is "
           "concentrated in short periods, as with censoring in an intermittent basin, the test has fewer independent "
           "periods than the effective sample size suggests.")
REASONS = {"accepted": "o", "significant, below the floor": "^", "not significant": "X",
           "significant, at or above the floor": "D"}
STRUCTURE_ORDER = ("one_informative", "fractional", "composites", "near_copies", "shared_errors")


def reason(r):
    """What the deciding round found for a member: accepted; significant but below the acceptance floor
    (the acceptance test would have passed it without the floor); not significant; significant and at or
    above the floor (possible only in an extra round, whose draws are fresh); or not computed (no round
    tested it)."""
    if r.get("source") == "accepted":
        return "accepted"
    p, level, effect, floor = (pd.to_numeric(pd.Series([r.get(k)]), errors="coerce").iloc[0]
                               for k in ("p_value", "level", "effect", "floor"))
    if pd.isna(p) or pd.isna(level):
        return "not computed"
    if p >= level:
        return "not significant"
    return "significant, below the floor" if effect < floor else "significant, at or above the floor"


def _usable(table):
    d = table[table.error.isna() & table.member.notna()].copy()
    for c in ("effect", "effective_sample_size", "p_value", "level", "floor"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["basin"] = d.basin.astype(str).str.zfill(8)
    d["reason"] = [reason(r) for r in d.to_dict("records")]
    return d


def summary(table):
    """One row per record length, structure, basin, mode and step: a bracket on the share of members recovered, conditional
    on the method's own estimates, and the counts behind it. recovered_lower: members found (selected, or
    carried by a formulation of an equally correct set: composites, B in their place) over all members.
    recovered_upper: the same over the members not judged immaterial by the method (materiality; a miss
    whose materiality is unknown counts as material). Neither is a strict bound: the method's estimates are
    noisy and conditional on the selection at the deciding round. Also: misses judged immaterial, misses of
    unknown materiality, misses that more effective samples could plausibly address (not significant, with an
    effect at or above the floor), members selected, members correct by an equivalent set, and misses by what
    the deciding round found."""
    d = _usable(table)
    rows = []
    for (years, st, b, m, step), g in d.groupby(["years", "structure", "basin", "mode", "step"]):
        miss = g[g.outcome == "missed"]
        found = int(g.outcome.isin(["selected", "substituted"]).sum())
        immaterial = int(((g.outcome == "missed") & (g.material == "no")).sum())
        addressable = miss[(miss.reason == "not significant") & (miss.effect >= miss.floor)]
        rows.append({"years": years, "structure": st, "basin": b, "mode": m, "step": step, "runs": g.seed.nunique(),
                     "members": len(g),
                     "recovered_lower": found / len(g) if len(g) else None,
                     "recovered_upper": found / (len(g) - immaterial) if len(g) > immaterial else None,
                     "missed_immaterial": immaterial,
                     "missed_material_unknown": int(((g.outcome == "missed") & (g.material == "unknown")).sum()),
                     "missed_more_data_could_address": len(addressable),
                     "selected": int((g.outcome == "selected").sum()),
                     "correct_by_equivalent_set": int((g.outcome == "substituted").sum()),
                     "missed": len(miss),
                     **{f"missed_{k.replace(', ', '_').replace(' ', '_')}": int((miss.reason == k).sum())
                        for k in ("significant, below the floor", "not significant",
                                  "significant, at or above the floor", "not computed")}})
    return pd.DataFrame(rows)


def _copy_fraction(step):
    """The near-copy's error at this step, as a multiple of the observations' measurement error."""
    from validation.c11.structures import NEAR_COPY_FRACTIONS
    return NEAR_COPY_FRACTIONS[int(step)]


def figures(table, prefix):
    """One figure per structure: effect size against effective sample size, one point per member and run,
    panels by basin (rows) and mode (columns; near copies also by the copy's error, as a multiple of the
    observations' measurement error). Colour: selected or
    missed. Symbol: what the deciding round found (reason). Members correct by an equally correct set, and
    members that no round tested, are not drawn; each panel's title counts them. Returns the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    d = _usable(table)
    colour = {"selected": "#257de0", "missed": "#f47230"}
    basins = sorted(d.basin.unique())
    floor = float(d.floor.dropna().iloc[0]) if d.floor.notna().any() else None
    drawn = d[d.effect.notna() & d.effective_sample_size.notna()]
    xlim = (SHOWN_FROM / 1.5, 1.5)
    ylim = ((drawn.effective_sample_size.min() / 1.5, drawn.effective_sample_size.max() * 1.5)
            if len(drawn) else (10, 1e4))
    paths = []
    for st in [s for s in STRUCTURE_ORDER if s in set(d.structure)]:
        x0 = d[d.structure == st]
        cols = [(m, s) for m in ("uncensored", "censored") if m in set(x0["mode"])
                for s in sorted(x0[x0["mode"] == m].step.unique())]
        fig, axes = plt.subplots(len(basins), len(cols), figsize=(3.6 * len(cols), 2.9 * len(basins)),
                                 squeeze=False, sharex=True, sharey=True)
        for i, b in enumerate(basins):
            for j, (m, step) in enumerate(cols):
                ax = axes[i][j]
                x = x0[(x0.basin == b) & (x0["mode"] == m) & (x0.step == step)]
                for (o, rs), y in x[x.effect.notna() & x.outcome.isin(list(colour))].groupby(["outcome", "reason"]):
                    ax.scatter(np.maximum(y.effect, SHOWN_FROM), y.effective_sample_size, marker=REASONS.get(rs, "o"),
                               s=30, c=colour[o], edgecolors="white", linewidths=0.6, alpha=0.85)
                if floor:
                    ax.axvline(floor, color="#666666", linewidth=0.9, linestyle="--")
                ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(*xlim); ax.set_ylim(*ylim)
                n = x.outcome.value_counts()
                extra = []
                if n.get("substituted", 0):
                    extra.append(f"{n['substituted']} correct by an equivalent set")
                untested = int(((x.outcome == "missed") & (x.reason == "not computed")).sum())
                if untested:
                    extra.append(f"{untested} missed, not tested")
                head = f"{b}, {m}" + (f", copy error {_copy_fraction(step):g}x" if st == "near_copies" else "")
                ax.set_title(f"{head}\nselected {n.get('selected', 0)}, missed {n.get('missed', 0)}"
                             + ("\n" + "; ".join(extra) if extra else ""), fontsize=8, color="#191919")
                ax.grid(True, color="#e6e6e6", linewidth=0.6); ax.set_axisbelow(True)
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)
                if i == len(basins) - 1:
                    ax.set_xlabel("Effect size in the deciding round", fontsize=8, color="#666666")
                if j == 0:
                    ax.set_ylabel("Effective sample size", fontsize=8, color="#666666")
        handles = ([Line2D([], [], marker="s", linestyle="", color=c, label=o.capitalize()) for o, c in colour.items()]
                   + [Line2D([], [], marker=mk, linestyle="", color="#666666", label=rs.capitalize())
                      for rs, mk in REASONS.items() if (x0.reason == rs).any()]
                   + ([Line2D([], [], color="#666666", linestyle="--", label=f"Acceptance floor ({floor:g})")]
                      if floor else []))
        fig.suptitle(f"{st.replace('_', ' ').capitalize()} (effect sizes below {SHOWN_FROM:g} drawn at {SHOWN_FROM:g})",
                     fontsize=10, color="#191919", y=0.995)
        import textwrap
        width = fig.get_size_inches()[0]
        caption = textwrap.fill(CAPTION, width=int(width * 14))
        fig.text(0.5, 0.004, caption, ha="center", va="bottom", fontsize=8, color="#666666")
        bottom = (caption.count("\n") + 1) * 0.16 / fig.get_size_inches()[1] + 0.01
        fig.legend(handles=handles, loc="upper center", ncol=min(len(handles), 4), frameon=False, fontsize=8,
                   bbox_to_anchor=(0.5, 1 - 0.3 / (2.9 * len(basins))))
        fig.tight_layout(rect=(0, bottom, 1, 1 - 0.9 / (2.9 * len(basins))))
        path = f"{prefix}_{st}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        paths.append(path)
    return paths


def main(argv=None):
    import argparse
    from model_selection.batch import read, run_tasks
    from validation.small_scale_study import EXE, paths
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plot", action="store_true", help="draw the figure from difficulty.csv")
    ap.add_argument("--root", default=os.environ.get("ROOT", "/work"))
    ap.add_argument("--exe", default=EXE)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--extra-rounds", action="store_true",
                    help="also run the extra round for members that no round of the run tested (costly)")
    a = ap.parse_args(argv)
    p = paths(a.root)
    runs_csv = os.path.join(p["c11"], "runs.csv")
    out_csv = os.path.join(p["c11"], "difficulty.csv")
    if a.plot:
        table = read(out_csv, COLUMNS)
        summary(table).to_csv(os.path.join(p["c11"], "difficulty_summary.csv"), index=False)
        for path in figures(table, os.path.join(p["c11"], "difficulty")) + [os.path.join(p["c11"], "difficulty_summary.csv")]:
            print(f"wrote {path}", flush=True)
        return
    from validation.c11.semi_synthetic import COLUMNS as RUN_COLUMNS
    runs = read(runs_csv, RUN_COLUMNS)
    runs = runs[runs.error.isna() & (runs.structure != "all_null")]
    sz = read(p["sizes"], ["basin", "sizes", "margins", "minutes", "error", "trace"])
    opts = dict(exe=a.exe, runs=p["runs"], daily=p["daily"], sizes=dict(zip(sz.basin, sz["sizes"])),
                keep=os.path.join(p["c11"], "results"), extra_rounds=a.extra_rounds)
    tasks = [(b, g.to_dict("records"), opts) for b, g in runs.groupby("basin")]
    if os.path.exists(out_csv):
        os.remove(out_csv)
    print(f"C11 difficulty: {len(runs)} runs in {len(tasks)} basins", flush=True)
    run_tasks(tasks, task, out_csv, COLUMNS, a.workers, lambda r: f"{r['basin']} difficulty",
              name=lambda t: t[0], task_row=lambda t: {"basin": t[0]})


if __name__ == "__main__":
    main()

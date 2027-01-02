"""C11 fully synthetic demo, group A: realizations through the released
pipeline, known answers on demand for the final sets reached, and the score.

  python -m validation.fully_synthetic.study run     --out DIR [--basins ...] [--seeds 1 2] [--years 20]
                                             [--modes uncensored censored] [--starts linear nonlinear nonlinear_oracle cmi cmi_exact] [--workers 4]
  python -m validation.fully_synthetic.study answers --out DIR [--workers 4]
  python -m validation.fully_synthetic.study score   --out DIR

run      one realization per (basin, seed, years, mode, start tier): the construction's flows for `years` water years
         (seed = the realization's seed and the pipeline's), with the search's formulations (nulls.py: the members,
         R1 and NU; R2 only in its fixed round), the pipeline as in the semi-synthetic runs
         (validation.c11.semi_synthetic.config), the cascade started in each tier asked for (--starts: linear,
         nonlinear, cmi; SelectionConfig.cascade_start; nonlinear_oracle: the nonlinear start with the true
         conditional means in the nonlinear tier's acceptance test, for the commission pass). After each search,
         RF's round (nulls.py): one round in the committed tier with the selection fixed at the final selection and
         RF, built from it, as the only candidate (columns rf_*; not yet for the nonlinear_oracle and cmi_exact
         starts). Appends to DIR/runs.csv; finished rows are skipped on a rerun.
answers  for every final selection reached: each formulation's claimed contribution, to the conditional mean
         (ondemand.py: a formulation outside the selection given the selection, a member given the other members;
         a member the free-form tier accepted also on that tier's quantity), whatever tiers the search passed
         through; and the same for the faithfulness check on a stable random sample of the selections
         (--faithfulness-share).
         Cached in DIR/answer_cache.json; computed once, reused by every realization that needs it.
score    DIR/realizations.csv (one row per realization: correct end point, false negatives and false positives with
         their sizes, each formulation's scoring tier, each member selected or not), DIR/summary.csv (rates by
         basin, mode, start tier, years), DIR/faithfulness_pairs.csv and DIR/faithfulness_summary.csv;
         the round-level commission scoring (commission.py) from the kept results: commission_realizations.csv and
         commission_summary.csv (first sufficient round, reported; backward pass, R1 round, any round); RF's round
         after each search, rf_summary.csv; the fixed rounds of DIR/rounds/, round_summary.csv (written first, and
         without runs or answers). Runs on any folder of these files, at any time, from the files alone once the
         answers are computed.
round    one acceptance round per realization with the selection fixed (R2's fixed round: --given the five members;
         or any set, for a targeted test, R2 then not a candidate): the tier's forward
         selection continued from the fixed set (the carried steps of validation/c11/difficulty.extra_round), one
         round, the remaining formulations as candidates, the run's settings (run_one). Each realization's winner,
         whether it was accepted, its p-value and effect, the samples, and the fingerprints of the construction and
         generator; DIR/rounds/<name>.csv, and its summary printed (the nulls exactly null given the set: acceptances,
         exact 97.5% upper bound on the rate, against alpha; the candidates accepted), as score's round_summary.csv.
  python -m validation.fully_synthetic.study round --out DIR --basin G --tier cmi --given A,B,C [--mode uncensored]
         [--years 20] [--first-seed 1] [--seeds 50] [--workers 2]
record   the same pipeline, with the same settings, on the basins' real benchmark records (the observations and the
         five members of BENCH/<gage>_benchmark_models.nc, no nulls), from the linear tier, uncensored and censored:
         where each real record's search ends (its tiers, the selection), for comparison with the constructions'
         runs. DIR/record/<gage>_<mode>.json.gz and .log, DIR/record/runs.csv.
  python -m validation.fully_synthetic.study record  --out DIR --bench BENCH [--basins ...] [--modes ...] [--workers 2]
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback


import numpy as np
import pandas as pd

from validation.fully_synthetic import nulls as NL
from validation.fully_synthetic.construction import BASINS, Construction, realization

KEY = ["basin", "seed", "years", "persistence", "mode", "start"]
START = {"linear": "linear", "nonlinear": "nonlinear", "nonlinear_oracle": "nonlinear", "cmi": "cmi",
         "cmi_exact": "cmi"}
"""Each run's start: the tier the cascade starts in. nonlinear: the method's own search, recording its regressions'
inaccuracy (oracle mode "measure"); nonlinear_oracle: the same search with the true conditional means in the
nonlinear tier's acceptance test (mode "replace"), for the commission pass (C11). cmi_exact: the free-form start on
the ensemble's free-form version (freeform_exact.py), uncensored, for the free-form tier's commission pass; it has
no known answers for the final set (errors of omission are scored on the ensemble itself)."""


# ------------------------------------------------------------------------------------------------ run
def run_one(task):
    import logging
    import warnings
    warnings.simplefilter("ignore")
    g, seed, years, persistence, mode, start, threads, out_dir = task
    from validation.fully_synthetic import fingerprint as FPR
    # the construction and the generator code the record comes from (fingerprint.py): a run is used only while both
    # are current
    row = dict(basin=g, seed=seed, years=years, persistence=persistence, mode=mode, start=start,
               construction=FPR.construction_id(g), generator=FPR.generator_code_id())
    t0 = time.time()
    try:
        from model_selection.io.basin import BasinData
        from model_selection.parallel import set_workers
        from model_selection.pipeline.pooled.pathway import run_pooled_analysis
        from model_selection.preprocessing.censoring import Censoring
        from model_selection.selection import SelectionConfig
        set_workers(threads)
        con = Construction(g)
        if start == "cmi_exact":
            # the ensemble's free-form version (freeform_exact.py): uncensored, independent samples, the record used
            # whole by the free-form tier (no longer than its sample cap)
            from validation.fully_synthetic import freeform_exact as FF
            if mode != "uncensored" or persistence != 1.0:
                raise ValueError("the free-form version is uncensored, with independent samples")
            dates, Qcon, levels = FF.realization(con, years, seed)
            if np.isfinite(Qcon).all(axis=1).sum() > SelectionConfig().cmi_max_n:
                raise ValueError("the free-form version's record must not exceed the tier's sample cap")
            names, Q = NL.ff_search_from(con, dates, Qcon, seed)
        else:
            # the search's formulations (nulls.py): the members, R1 and NU
            dates, Qcon = realization(con, years, seed, persistence)
            names, Q = NL.search_from(con, dates, Qcon, seed)
            levels = None
        s = lambda i: pd.Series(Q[:, i], index=dates)
        data = BasinData(gage=g, formulations={n: s(i) for i, n in enumerate(names) if i > 0}, obs=s(0))
        tier_start, oracle = START[start], None
        if tier_start == "nonlinear":
            # the nonlinear start (C11): the method's own search measures its regressions' inaccuracy against the
            # true conditional means; the oracle search uses them in the acceptance test (oracle_means.py)
            from validation.fully_synthetic.oracle_means import FSOracle
            oracle = FSOracle(con, dates, Qcon, mode="replace" if start == "nonlinear_oracle" else "measure",
                              extra={"NU": Q[:, names.index("NU")]})
        cfg = SelectionConfig(measure="cascade", cascade_start=tier_start, seed=seed, n_jobs=threads,
                              equivalence_checks=False, information_checks=False)
        res = run_pooled_analysis(data, cfg, censoring=Censoring(0.9) if mode == "censored" else None,
                                  oracle=oracle)
        # keep the result: the round-level commission scoring reads its rounds (commission.py)
        import gzip
        import json
        from model_selection.pipeline.results import pooled_result_to_dict
        os.makedirs(os.path.join(out_dir, "results", g), exist_ok=True)
        with gzip.open(os.path.join(out_dir, "results", g, _stem(task) + ".json.gz"), "wt",
                       encoding="utf-8") as fh:
            json.dump(pooled_result_to_dict(res), fh, default=str)
        if not res.committed_tier:
            raise RuntimeError("the cascade committed no tier")
        row.update(selected=";".join(sorted(res.selection.selected)), committed_tier=res.committed_tier, error="")
        row.update(rf_round(con, dates, data, list(res.selection.selected), res.committed_tier, mode, seed, start,
                            threads, Qcon=Qcon, levels=levels, lag=res.min_temporal_lag))
    except Exception as e:  # noqa: BLE001
        logging.getLogger(__name__).exception("run failed")
        row.update(selected="", committed_tier="", error=f"{type(e).__name__}: {e} | {traceback.format_exc()[-400:]}".replace("\n", " / "))
    row["minutes"] = round((time.time() - t0) / 60, 2)
    return row


def refuse_stale(basins):
    """Stop when a construction no longer matches the code that builds it (Construction.stale)."""
    stale = [r for g in sorted(set(basins)) for r in Construction(g).stale()]
    if stale:
        raise SystemExit("stale constructions, nothing run:\n  " + "\n  ".join(stale))


def cmd_run(a):
    refuse_stale(a.basins)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "runs.csv")
    done = set()
    if os.path.exists(path):
        r = _current(pd.read_csv(path, dtype={"basin": str}), path)
        r = r[r.error.isna() | (r.error == "")]
        done = {tuple(str(x) for x in t) for t in r[KEY].itertuples(index=False)}
    tasks = [(g, s, y, pf, m, ms, a.threads, a.out) for s in a.seeds for y in a.years for pf in a.persistence
             for g in a.basins for m in a.modes for ms in a.starts
             if ms != "cmi_exact" or (m == "uncensored" and pf == 1.0)]     # the free-form version: uncensored, iid
    tasks = [t for t in tasks if tuple(str(x) for x in t[:6]) not in done]
    print(f"{len(tasks)} runs to do ({a.workers} workers, {a.threads} thread(s) each)", flush=True)
    # the batch runner (model_selection.batch.run_tasks), as the semi-synthetic step: each run logs the pipeline's
    # rounds and steps, with timings, to results/<basin>/<run>.log and to the console with the run's name in
    # front; a heartbeat lists the runs in progress; each finished run appends its row to runs.csv
    from model_selection.batch import run_tasks
    name = lambda t: f"{t[0]} seed {t[1]} {t[2]} yr {t[4]} start {t[5]}"
    run_tasks(tasks, run_one, path, COLUMNS, a.workers, describe=_describe, name=name,
              task_row=lambda t: dict(zip(KEY, t[:6])),
              log_path=lambda t: os.path.join(a.out, "results", t[0], _stem(t) + ".log"))


RF_COLUMNS = ["rf_tier", "rf_accepted", "rf_p_value", "rf_effect", "rf_n_samples", "rf_inaccuracy", "rf_violation",
              "rf_note"]
COLUMNS = KEY + ["construction", "generator", "selected", "committed_tier"] + RF_COLUMNS + ["error", "minutes",
                                                                                            "peak_gb"]


def rf_round(con, dates, data, selected, tier_name, mode, seed, start, threads, Qcon=None, levels=None,
             lag=None) -> dict:
    """RF's round after a search (G.5.3, C11): one round in the committed tier, with the selection fixed at the final
    selection and RF, the mean of the selected formulations' flows times independent noise, as the only candidate.
    RF is null given that selection by construction, so an acceptance is a false positive. In the nonlinear starts
    the round has the search's oracle (nonlinear_oracle: the true conditional means in the acceptance test, RF's
    included; nonlinear: measured), and its measured inaccuracy is recorded; in the free-form version (cmi_exact)
    RF is built as that version's nulls are, and the share of samples whose permutation partner differs in what RF
    depends on is recorded (0 where the tier's condition holds exactly)."""
    out = dict(rf_tier=tier_name, rf_accepted="", rf_p_value="", rf_effect="", rf_n_samples="", rf_inaccuracy="",
               rf_violation="", rf_note="")
    if not selected:
        return dict(out, rf_note="empty final selection: no RF")
    try:
        from model_selection.io.basin import BasinData
        sel_flows = np.column_stack([data.formulations[f].to_numpy() for f in selected])
        rf = NL.ff_rf_flow(sel_flows, seed) if start == "cmi_exact" else NL.rf_flow(con, dates, sel_flows, seed)
        forms = {f: data.formulations[f] for f in selected}
        forms["RF"] = pd.Series(rf, index=data.obs.index)
        oracle = None
        if START[start] == "nonlinear" and tier_name == "nonlinear":
            from validation.fully_synthetic.oracle_means import FSOracle
            oracle = FSOracle(con, dates, Qcon, mode="replace" if start == "nonlinear_oracle" else "measure",
                              extra={"NU": data.formulations["NU"].to_numpy()},
                              means={"RF": (rf, list(selected), sel_flows)})
        r = fixed_round(BasinData(gage=data.gage, formulations=forms, obs=data.obs), selected, tier_name, mode, seed,
                        threads, oracle=oracle)
        out.update(rf_accepted=r["accepted"], rf_p_value=r["p_value"], rf_effect=r["effect"],
                   rf_n_samples=r["n_samples"], rf_inaccuracy="" if r["inaccuracy"] is None else r["inaccuracy"])
        if start == "cmi_exact":
            from validation.fully_synthetic import freeform_exact as FF
            Qrf = np.column_stack([data.obs.to_numpy(), sel_flows, rf])
            v = FF.violations(con, dates, Qrf, levels, list(selected), ["RF"], lag or 1,
                              names=["QObs"] + list(selected) + ["RF"], parents=list(selected))
            out["rf_violation"] = v["RF"]
        elif START[start] == "nonlinear" and tier_name != "nonlinear":
            out["rf_note"] = f"the search ended in the {tier_name} tier: the round has no oracle"
        return out
    except Exception as e:  # noqa: BLE001
        return dict(out, rf_note=f"RF round failed: {type(e).__name__}: {e}")


def _stem(t):
    g, seed, years, persistence, mode, start = t[:6]
    return f"s{seed}_y{years}_p{persistence:g}_{mode}_{start}"


def _describe(row):
    msg = row.get("error") or f"selected {row.get('selected') or '(none)'}, ended in {row.get('committed_tier')}"
    return f"{row['basin']} seed {row['seed']} {row['years']} yr {row['mode']} start {row['start']}: {msg}"


def _current(r, path):
    """The rows of runs.csv made from the installed construction and the current generator code (fingerprint.py);
    the others (older rows have no fingerprints) are reported and left out. Of repeated runs the last is kept."""
    from validation.fully_synthetic import fingerprint as FPR
    if r.empty:
        return r
    r = r.copy()
    r["basin"] = r.basin.astype(str).str.zfill(8)
    for col in ("construction", "generator"):
        if col not in r:
            r[col] = ""
    ok = (r.construction.astype(str) == r.basin.map(FPR.construction_id)) & \
         (r.generator.astype(str) == FPR.generator_code_id())
    if (~ok).any():
        print(f"{path}: {int((~ok).sum())} of {len(r)} runs come from an earlier construction or generator and are "
              f"not used", flush=True)
    r = r[ok]
    err = r.error.fillna("").astype(str) != ""
    return pd.concat([r[~err].drop_duplicates(subset=KEY, keep="last"), r[err]])


# ------------------------------------------------------------------------------------------------ answers
def _runs(out, exact=False):
    """The finished runs from the installed constructions: the ensemble's (exact=False, scored for omission and
    commission) or also the free-form version's (exact=True, commission only)."""
    p = os.path.join(out, "runs.csv")
    r = _current(pd.read_csv(p, dtype={"basin": str}), p).fillna({"selected": "", "error": ""})
    r["basin"] = r.basin.str.zfill(8)
    r = r[r.error == ""]
    return r if exact else r[r.start != "cmi_exact"]


def _result_path(out, r):
    return os.path.join(out, "results", r.basin,
                        f"s{r.seed}_y{r.years}_p{float(r.persistence):g}_{r['mode']}_{r.start}.json.gz")


def _scored(out, runs):
    """Each run with its final selection and every formulation's scoring tier (ondemand.scoring_tiers), from its
    kept result. The selection in the result must be the one in runs.csv."""
    from validation.fully_synthetic import ondemand as O
    from validation.fully_synthetic.commission import load_result
    done = []
    for _, r in runs.iterrows():
        p = _result_path(out, r)
        if not os.path.exists(p):
            raise SystemExit(f"the kept result is missing: {p}")
        res = load_result(p)
        sel = [x for x in r.selected.split(";") if x]
        if sorted(res.get("pooled_selected") or []) != sorted(sel):
            raise SystemExit(f"{p}: the kept result's selection differs from runs.csv")
        if res.get("committed_tier") != r.committed_tier:
            raise SystemExit(f"{p}: the kept result's committed tier differs from runs.csv")
        done.append((r, sel, O.scoring_tiers(res, NL.search_formulations(Construction(r.basin)))))
    return done


def _selection_key(r, sel, tiers):
    return f"{r.basin}|{r['mode']}|{','.join(sorted(sel))}|" + ",".join(
        f"{c}:{v['tier']}" for c, v in sorted(tiers.items()) if not c.startswith("_"))


def needed(out, runs, share, cache=None):
    """The answers the score needs. The faithfulness check's second stage depends on its first stage's answers,
    so it is included only when cache holds them (the answers step runs the two stages in turn)."""
    from validation.fully_synthetic import ondemand as O
    need = set()
    for r, sel, tiers in _scored(out, runs):
        need.update(O.tasks_for(r.basin, r["mode"], tiers, sel))
        if O.in_faithfulness_sample(_selection_key(r, sel, tiers), share):
            first = O.faithfulness_tasks(r.basin, r["mode"], tiers, sel)
            need.update(first)
            if cache is not None and all(O._key(*t) in cache for t in first):
                vals = {t[3]: cache[O._key(*t)]["value"] for t in first}
                need.update(O.faithfulness_tasks(r.basin, r["mode"], tiers, sel, vals))
    return sorted(need)


def answer_one(task):
    from validation.fully_synthetic import ondemand as O
    g, mode, tier, c, Z = task
    t0 = time.time()
    r = O.compute(g, mode, tier, c, list(Z))
    return task, dict(r, seconds=round(time.time() - t0, 1))


def cmd_answers(a):
    if os.path.exists(os.path.join(a.out, "runs.csv")):
        refuse_stale(pd.read_csv(os.path.join(a.out, "runs.csv"), dtype={"basin": str}).basin)
    from validation.fully_synthetic import ondemand as O
    O.CACHE = os.path.join(a.out, "answer_cache.json")
    cache = O._load()
    done = lambda t, v: (cache.__setitem__(O._key(*t), v), O._save(cache),
                         print(f"{t[0]} {t[1]} {t[2]}: {t[3]} given {','.join(t[4]) or '(nothing)'} = "
                               f"{v['value']:.4f}" + (f" +- {v['se']:.4f}" if v['se'] else "") + f" ({v['seconds']} s)",
                               flush=True))
    runs = _runs(a.out)
    for stage in ("first", "second"):          # the faithfulness check's second stage needs the first's answers
        todo = [t for t in needed(a.out, runs, a.faithfulness_share, cache) if O._key(*t) not in cache]
        print(f"{stage} stage: {len(todo)} answers to compute ({a.workers} workers)", flush=True)
        if a.workers <= 1:
            for t in todo:
                done(*answer_one(t))
        else:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(a.workers) as ex:
                for f in as_completed([ex.submit(answer_one, t) for t in todo]):
                    done(*f.result())


# ------------------------------------------------------------------------------------------------ score
def cmd_score(a):
    round_summary(a.out)                   # the fixed rounds need no answers: always scored first
    if not os.path.exists(os.path.join(a.out, "runs.csv")):
        return
    refuse_stale(pd.read_csv(os.path.join(a.out, "runs.csv"), dtype={"basin": str}).basin)
    from validation.fully_synthetic import ondemand as O
    O.CACHE = os.path.join(a.out, "answer_cache.json")
    cache = O._load()
    runs = _runs(a.out)
    missing = [t for t in needed(a.out, runs, a.faithfulness_share, cache) if O._key(*t) not in cache]
    if missing:
        raise SystemExit(f"{len(missing)} answers not computed yet: run the answers step first")
    rows, pairs, seen = [], [], set()
    for r, sel, tiers in _scored(a.out, runs):
        s = O.score_final_set(r.basin, r["mode"], tiers, sel, cache=cache)
        fn, fp = s["false_negatives"], s["false_positives"]
        rows.append(dict(basin=r.basin, seed=r.seed, years=r.years, persistence=r.persistence, mode=r["mode"],
                         start=r.start, committed_tier=r.committed_tier, selected=r.selected,
                         correct=float(s["correct"]),
                         n_false_negatives=len(fn), largest_false_negative=max(fn.values()) if fn else 0.0,
                         false_negatives=";".join(f"{k}:{v:.4f}" for k, v in sorted(fn.items())),
                         n_false_positives=len(fp),
                         false_positives=";".join(f"{k}:{v:.4f}" for k, v in sorted(fp.items())),
                         tiers=";".join(f"{k}:{v}" for k, v in sorted(s["tiers"].items())),
                         mixed_tiers=len(set(s["tiers"].values())) > 1,
                         flags=" | ".join(s["flags"]), unsettled=";".join(s["unsettled"]),
                         **{k: v for k, v in s.items() if k.startswith("selected_")}))
        key = _selection_key(r, sel, tiers)
        if key not in seen and O.in_faithfulness_sample(key, a.faithfulness_share):
            seen.add(key)
            pairs += [dict(p, start=r.start) for p in O.faithfulness_pairs(r.basin, r["mode"], tiers, sel, cache)]
    t = pd.DataFrame(rows)
    if pairs or seen:
        fp_ = pd.DataFrame(pairs, columns=None if pairs else ["basin", "mode", "selected", "c1", "c1_tier", "c2",
                                                              "c2_tier", "violation"])
        fp_.to_csv(os.path.join(a.out, "faithfulness_pairs.csv"), index=False)
        sampled = pd.Series([tuple(k.split("|")[:2]) for k in sorted(seen)]).value_counts()
        fs = []
        for (g, m), n_sel in sorted(sampled.items()):
            sub = fp_[(fp_.basin == g) & (fp_["mode"] == m)]
            fs.append(dict(basin=g, mode=m, selections_sampled=int(n_sel), share_sampled=a.faithfulness_share,
                           eligible_pairs=len(sub), violations=int(sub.violation.sum()) if len(sub) else 0,
                           share=float(sub.violation.mean()) if len(sub) else np.nan))
        pd.DataFrame(fs).to_csv(os.path.join(a.out, "faithfulness_summary.csv"), index=False)
        print(pd.DataFrame(fs).to_string(index=False))
    if len(t):
        t.to_csv(os.path.join(a.out, "realizations.csv"), index=False)
        sel_cols = [c for c in t.columns if c.startswith("selected_")]
        agg = {"correct": "mean", "n_false_negatives": "mean", "largest_false_negative": "mean",
               "n_false_positives": "mean", "mixed_tiers": "mean", **{c: "mean" for c in sel_cols}}
        by = ["basin", "mode", "start", "years", "persistence"]
        summ = t.groupby(by).agg(agg)
        summ.insert(0, "realizations", t.groupby(by).size())
        summ = summ.reset_index()
        summ.to_csv(os.path.join(a.out, "summary.csv"), index=False)
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print(summ.round(3).to_string(index=False))
    # round-level commission (C11 draft): from the kept results
    from validation.fully_synthetic import commission as CM
    crow = []
    for _, r in _runs(a.out, exact=True).iterrows():
        p = _result_path(a.out, r)
        if os.path.exists(p):
            con = Construction(r.basin)
            res = CM.load_result(p)
            row = CM.score_rounds(con, res)
            if r.start == "cmi_exact":
                row.update(CM.exactness(con, res, int(r.years), int(r.seed)))
            crow.append(dict(basin=r.basin, seed=r.seed, years=r.years, persistence=r.persistence, mode=r["mode"],
                             start=r.start, **row))
    if crow:
        c = pd.DataFrame(crow)
        c.to_csv(os.path.join(a.out, "commission_realizations.csv"), index=False)
        cr = CM.rates(c, by=("basin", "mode", "start", "years", "persistence"))
        cr.to_csv(os.path.join(a.out, "commission_summary.csv"), index=False)
        with pd.option_context("display.width", 200, "display.max_columns", 40):
            print(cr.round(3).to_string(index=False))
    # RF's round after each search (runs.csv rf_*): RF is null given the final selection, so each acceptance is a
    # false positive; by basin, mode, start, years and the tier of the round, with the exact 97.5% upper bound
    rfr = _runs(a.out)
    if "rf_accepted" in rfr:
        rfr = rfr[rfr.rf_accepted.astype(str).isin(["True", "False"])]
    if "rf_accepted" in rfr and len(rfr):
        from scipy import stats
        rows = []
        for key, grp in rfr.groupby(["basin", "mode", "start", "years", "rf_tier"]):
            k, n = int((grp.rf_accepted.astype(str) == "True").sum()), len(grp)
            rows.append(dict(zip(["basin", "mode", "start", "years", "rf_tier"], key), rounds=n, accepted=k,
                             rate=k / n, upper_97_5=float(stats.beta.ppf(0.975, k + 1, n - k))))
        rs_ = pd.DataFrame(rows)
        rs_.to_csv(os.path.join(a.out, "rf_summary.csv"), index=False)
        print("RF's round (null given the final selection):")
        print(rs_.round(3).to_string(index=False))
    if len(t) and t.unsettled.astype(bool).any():
        print("NOTE: some sampled answers reached the draw cap with their side of the floor unsettled: "
              + ", ".join(sorted(set(";".join(t.unsettled).split(";")) - {""})))


# ------------------------------------------------------------------------------------------------ round
ROUND_COLUMNS = ["basin", "seed", "years", "mode", "tier", "version", "given", "construction", "generator", "winner", "accepted", "p_value",
                 "effect", "n_samples", "inaccuracy", "violation", "candidates", "error", "minutes", "peak_gb"]


def prepared(data, cfg, censoring):
    """(sample, tiers) as run_pooled_analysis builds them for `data` with `cfg`, stopped before selection (the
    pathway's own preparation and the stage's own cascade; as validation/c11/difficulty.prepared)."""
    import model_selection.pipeline.pooled.pathway as pathway
    from model_selection.selection.tiers import build_cascade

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
        pathway.run_pooled_analysis(data, cfg, censoring=censoring)
    except _Stop:
        pass
    finally:
        pathway.run_selection_stage = real
    from model_selection.statistics.regression.kernel_residuals import set_low_rank
    set_low_rank(seen["selection"].nonlinear_rank)
    return seen["sample"], build_cascade(seen["selection"], seen["adequacy"], seen["multivariate"], seen["tiers"])


def fixed_round(data, given, tier_name, mode, seed, threads, oracle=None) -> dict:
    """One acceptance round in the tier `tier_name`, with the selection fixed at `given` and every other formulation
    of `data` a candidate: the tier's forward selection continued from the fixed set (carried steps), with the run's
    settings (run_one). Returns the round's winner, accepted, p_value, effect and n_samples."""
    from model_selection.preprocessing.censoring import Censoring
    from model_selection.selection import SelectionConfig
    from model_selection.selection.greedy import SelectionStep, greedy_forward_selection
    unknown = [f for f in given if f not in data.formulations]
    if unknown:
        raise ValueError(f"not formulations of the ensemble: {unknown}")
    cfg = SelectionConfig(measure="cascade", cascade_start=START.get(tier_name, tier_name), seed=seed,
                          n_jobs=threads, equivalence_checks=False, information_checks=False)
    sample, tiers = prepared(data, cfg, Censoring(0.9) if mode == "censored" else None)
    if oracle is not None:                  # the nonlinear tier's acceptance test, as run_selection_stage gives it
        from model_selection.selection.stage import _set_oracle
        _set_oracle(tiers, oracle)
    tier = next(t for t in tiers if t.name == tier_name)
    carried = [SelectionStep(formulation=f, association=0.0, p_value=0.0, accepted=True, n_selected_before=i,
                             n_candidates_tested=0, dependence_lag=0, tier=tier_name) for i, f in enumerate(given)]
    res = greedy_forward_selection(tier.sample or sample, tier, n_permutations=cfg.resolved_n_permutations,
                                   alpha=cfg.alpha, rng=np.random.default_rng([int(seed), 104729]),
                                   min_samples_per_dimension=cfg.min_samples_per_dimension,
                                   carried_steps=carried, max_selected=len(given) + 1, information_checks=False)
    if len(res.trajectory) <= len(given):
        raise RuntimeError(f"no round ran after the fixed set: {res.stopped_reason}")
    st = res.trajectory[len(given)]
    o = (getattr(st, "dependence", None) or {}).get("oracle") if isinstance(getattr(st, "dependence", None), dict) \
        else None
    inacc = float(o["product_sqrt_n"].get(st.formulation, max(o["product_sqrt_n"].values()))) if o else None
    return dict(winner=st.formulation, accepted=bool(st.accepted), p_value=float(st.p_value), effect=float(st.effect),
                n_samples=len((tier.sample or sample).obs), inaccuracy=inacc)


def round_one(task):
    import warnings
    warnings.simplefilter("ignore")
    g, seed, years, mode, tier_name, given, threads, version = task
    from validation.fully_synthetic import fingerprint as FPR
    row = dict(basin=g, seed=seed, years=years, mode=mode, tier=tier_name, given=";".join(given))
    t0 = time.time()
    try:
        row.update(construction=FPR.construction_id(g), generator=FPR.generator_code_id())
        from model_selection.io.basin import BasinData
        from model_selection.parallel import set_workers
        set_workers(threads)
        con = Construction(g)
        # the search's formulations (nulls.py); R2 is a candidate only in its fixed round, given all the members
        with_r2 = all(m in given for m in con.names[1:])
        oracle, levels = None, None
        if version == "exact":               # the free-form version (freeform_exact.py): uncensored, independent
            from validation.fully_synthetic import freeform_exact as FF
            if mode != "uncensored" or tier_name != "cmi":
                raise ValueError("the free-form version is uncensored and tested in the free-form tier")
            dates, Qcon, levels = FF.realization(con, years, seed)
            names, Q = NL.ff_search_from(con, dates, Qcon, seed, with_r2=with_r2)
        else:
            dates, Qcon = realization(con, years, seed)
            names, Q = NL.search_from(con, dates, Qcon, seed, with_r2=with_r2)
        if version in ("oracle", "measure"):  # the nonlinear tier with the true conditional means (or measured)
            if tier_name != "nonlinear":
                raise ValueError("the oracle is for the nonlinear tier")
            from validation.fully_synthetic.oracle_means import FSOracle
            means = {}
            if with_r2:
                mf = np.column_stack([Q[:, names.index(m)] for m in con.names[1:]])
                means["R2"] = (Q[:, names.index("R2")], list(con.names[1:]), mf)
            oracle = FSOracle(con, dates, Qcon, mode="replace" if version == "oracle" else "measure",
                              extra={"NU": Q[:, names.index("NU")]}, means=means)
        s = lambda i: pd.Series(Q[:, i], index=dates)
        data = BasinData(gage=g, formulations={n: s(i) for i, n in enumerate(names) if i > 0}, obs=s(0))
        r = fixed_round(data, given, tier_name, mode, seed, threads, oracle=oracle)
        r["inaccuracy"] = "" if r["inaccuracy"] is None else r["inaccuracy"]
        if version == "exact":
            from validation.fully_synthetic import freeform_exact as FF
            cands = [c for c in names[1:] if c not in given]
            v = FF.violations(con, dates, Q, levels, list(given), cands, 1, names=names)
            r["violation"] = max(v.values()) if v else 0.0
        row.update(r, version=version, candidates=";".join(c for c in data.formulations if c not in given), error="")
    except Exception as e:  # noqa: BLE001
        import logging
        logging.getLogger(__name__).exception("round failed")
        row.update(winner="", accepted="", p_value="", effect="", n_samples="", inaccuracy="", violation="",
                   version=version, candidates="", error=f"{type(e).__name__}: {e}")
    row["minutes"] = round((time.time() - t0) / 60, 2)
    return row


def cmd_round(a):
    given = [f for f in a.given.split(",") if f]
    name = (f"{a.basin}_{a.mode}_{a.tier}{'' if a.version == 'method' else '_' + a.version}_y{a.years}"
            f"_given_{'+'.join(given)}")
    os.makedirs(os.path.join(a.out, "rounds"), exist_ok=True)
    path = os.path.join(a.out, "rounds", name + ".csv")
    done = set()
    if os.path.exists(path):
        done = {int(x) for x in current_rounds(pd.read_csv(path, dtype={"basin": str}, keep_default_na=False))[0].seed}
    tasks = [(a.basin, sd, a.years, a.mode, a.tier, given, a.threads, a.version)
             for sd in range(a.first_seed, a.first_seed + a.seeds) if sd not in done]
    print(f"{len(tasks)} targeted rounds to do: {name} ({a.workers} workers)", flush=True)
    from model_selection.batch import run_tasks
    run_tasks(tasks, round_one, path, ROUND_COLUMNS, a.workers,
              describe=lambda row: f"seed {row['seed']}: " + (row.get("error") or
                  f"winner {row.get('winner')}, {'ACCEPTED' if row.get('accepted') else 'not accepted'} "
                  f"(p {row.get('p_value')}, effect {row.get('effect')}, {row.get('n_samples')} samples)"),
              name=lambda t: f"{t[0]} seed {t[1]} {t[4]} round given {'+'.join(t[5])}",
              task_row=lambda t: dict(basin=t[0], seed=t[1], years=t[2], mode=t[3], tier=t[4], version=t[7],
                                      given=";".join(t[5])),
              log_path=lambda t: os.path.join(a.out, "rounds", f"{name}_s{t[1]}.log"))
    round_summary(a.out, files=[path])


def current_rounds(r):
    """(rows, left_out, unverified) of a round file: the successful rounds of the current harness. Left out: rows
    from before it (no version) and rows whose fingerprints name an earlier construction or generator. Unverified:
    rows of the current harness written before the fingerprints were recorded (kept, and counted)."""
    from validation.fully_synthetic import fingerprint as FPR
    r = r.copy()
    if r.empty:
        return r, 0, 0
    r["basin"] = r.basin.astype(str).str.zfill(8)
    for col in ("version", "construction", "generator", "error"):
        if col not in r:
            r[col] = ""
    r = r[r.error.astype(str) == ""]
    has = (r.construction.astype(str) != "") & (r.generator.astype(str) != "")
    ok = (r.construction.astype(str) == r.basin.map(FPR.construction_id)) & \
         (r.generator.astype(str) == FPR.generator_code_id())
    keep = (r.version.astype(str) != "") & (ok | ~has)
    return r[keep], int((~keep).sum()), int((keep & ~has).sum())


def round_summary(out, files=None):
    """The fixed rounds' commission (rounds/*.csv, or `files`), written to round_summary.csv when all are read: a
    formulation is scored as a null only where it is exactly null given the fixed set (nulls.exact_nulls): NU always,
    R1 once its member is in the set, R2 once every member is. Any other formulation is a candidate there, whose
    acceptance is judged against the method's claim (its contribution and the floor), not against alpha."""
    import glob
    from scipy import stats
    every = files is None
    files = sorted(glob.glob(os.path.join(out, "rounds", "*.csv"))) if every else files
    parts, left, unverified = [], 0, 0
    for f in files:
        r, n_left, n_unv = current_rounds(pd.read_csv(f, dtype={"basin": str}, keep_default_na=False))
        if n_left:
            print(f"{f}: {n_left} rounds from before the current harness or from an earlier construction or "
                  f"generator are not used", flush=True)
        left, unverified = left + n_left, unverified + n_unv
        parts.append(r)
    r = pd.concat(parts) if parts else pd.DataFrame()
    rows = []
    if len(r):
        r["years"] = r.years.astype(int)
        for key, g in r.drop_duplicates(["basin", "mode", "tier", "version", "years", "given", "seed"], keep="last") \
                       .groupby(["basin", "mode", "tier", "version", "years", "given"]):
            nulls = NL.exact_nulls(Construction(key[0]), [x for x in key[5].split(";") if x])
            acc = g[g.accepted.astype(str) == "True"]
            k, n = int(acc.winner.isin(nulls).sum()), len(g)
            rows.append(dict(zip(["basin", "mode", "tier", "version", "years", "given"], key), rounds=n,
                             nulls=";".join(nulls), null_accepted=k, rate=k / n,
                             upper_97_5=float(stats.beta.ppf(0.975, k + 1, n - k)),
                             candidates_accepted=";".join(f"{w}:{c}" for w, c in
                                                          acc[~acc.winner.isin(nulls)].winner.value_counts().items()),
                             unverified=int(((g.construction.astype(str) == "") |
                                             (g.generator.astype(str) == "")).sum())))
    s = pd.DataFrame(rows)
    if every:
        s.to_csv(os.path.join(out, "round_summary.csv"), index=False)
    if len(s):
        print("Fixed rounds (the nulls exactly null given the set, against alpha 0.05; exact 97.5% upper bound; "
              "candidates judged against the claim):")
        print(s.round(3).to_string(index=False))
        if unverified:
            print(f"{unverified} rounds were written before fingerprints were recorded (the current harness; kept)")
    return s


# ------------------------------------------------------------------------------------------------ record
RECORD_COLUMNS = ["basin", "mode", "selected", "committed_tier", "tiers", "error", "minutes", "peak_gb"]


def record_data(bench, g):
    """The basin's real benchmark record as BasinData: the observations and the five members, every day of the file
    (missing values stay missing; the pipeline handles gaps)."""
    import xarray as xr
    from model_selection.io.basin import BasinData
    df = xr.open_dataset(os.path.join(bench, f"{g}_benchmark_models.nc")).to_dataframe()
    df.index = pd.to_datetime(df.index)
    members = [n for n in Construction(g).names if n != "QObs"]
    return BasinData(gage=g, formulations={n: df[n].astype(float) for n in members}, obs=df["QObs"].astype(float))


def record_one(task):
    import warnings
    warnings.simplefilter("ignore")
    g, mode, bench, threads, out_dir = task
    row = dict(basin=g, mode=mode)
    t0 = time.time()
    try:
        from model_selection.parallel import set_workers
        from model_selection.pipeline.pooled.pathway import run_pooled_analysis
        from model_selection.preprocessing.censoring import Censoring
        from model_selection.selection import SelectionConfig
        set_workers(threads)
        # the settings of the constructions' runs (run_one), from the linear tier
        cfg = SelectionConfig(measure="cascade", cascade_start="linear", seed=1, n_jobs=threads,
                              equivalence_checks=False, information_checks=False)
        res = run_pooled_analysis(record_data(bench, g), cfg, censoring=Censoring(0.9) if mode == "censored" else None)
        import gzip
        from model_selection.pipeline.results import pooled_result_to_dict
        d = pooled_result_to_dict(res)
        with gzip.open(os.path.join(out_dir, "record", f"{g}_{mode}.json.gz"), "wt", encoding="utf-8") as fh:
            json.dump(d, fh, default=str)
        traj = d.get("pooled_trajectory") or []
        row.update(selected=";".join(sorted(d.get("pooled_selected") or [])), committed_tier=d.get("committed_tier"),
                   tiers=";".join(f"{st['formulation']}:{st.get('tier')}" for st in traj if st.get("accepted")),
                   error="")
    except Exception as e:
        import logging
        logging.getLogger(__name__).exception("run failed")
        row.update(selected="", committed_tier="", tiers="", error=f"{type(e).__name__}: {e}")
    row["minutes"] = round((time.time() - t0) / 60, 2)
    return row


def cmd_record(a):
    os.makedirs(os.path.join(a.out, "record"), exist_ok=True)
    path = os.path.join(a.out, "record", "runs.csv")
    done = set()
    if os.path.exists(path):
        r = pd.read_csv(path, dtype={"basin": str}, keep_default_na=False)
        done = {(b, m) for b, m, e in zip(r.basin, r["mode"], r.error) if not e}
    tasks = [(g, m, a.bench, a.threads, a.out) for g in a.basins for m in a.modes if (g, m) not in done]
    print(f"{len(tasks)} real-record runs to do ({a.workers} workers, {a.threads} thread(s) each)", flush=True)
    from model_selection.batch import run_tasks
    run_tasks(tasks, record_one, path, RECORD_COLUMNS, a.workers,
              describe=lambda row: f"{row['basin']} {row['mode']} (real record): "
                                   + (row.get("error") or f"selected {row.get('selected') or '(none)'}, ended in {row.get('committed_tier')}"),
              name=lambda t: f"{t[0]} {t[1]} real record", task_row=lambda t: dict(basin=t[0], mode=t[1]),
              log_path=lambda t: os.path.join(a.out, "record", f"{t[0]}_{t[1]}.log"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "answers", "score", "record", "round"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--workers", type=int, default=4)
        if name in ("answers", "score"):
            p.add_argument("--faithfulness-share", type=float, default=0.1,
                           help="the share of distinct selections in the faithfulness check's stable random sample")
        if name == "run":
            p.add_argument("--basins", nargs="+", default=BASINS)
            p.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
            p.add_argument("--years", type=int, nargs="+", default=[20])
            p.add_argument("--persistence", type=float, nargs="+", default=[1.0],
                           help="kept for the records' layout: only 1 (the fitted transition) is defined")
            p.add_argument("--modes", nargs="+", default=["uncensored", "censored"])
            p.add_argument("--starts", nargs="+", default=["linear", "nonlinear", "nonlinear_oracle", "cmi", "cmi_exact"],
                           choices=list(START))
            p.add_argument("--threads", type=int, default=2)
        if name == "round":
            p.add_argument("--basin", required=True)
            p.add_argument("--tier", required=True, choices=["linear", "nonlinear", "cmi"])
            p.add_argument("--version", default="method", choices=["method", "oracle", "measure", "exact"],
                           help="method: the method's own round; oracle: the nonlinear tier with the true conditional "
                                "means in its acceptance test (measure: its own regressions, their inaccuracy "
                                "measured); exact: the free-form version (freeform_exact.py), free-form tier")
            p.add_argument("--given", required=True, help="the fixed selection, comma-separated")
            p.add_argument("--mode", default="uncensored", choices=["uncensored", "censored"])
            p.add_argument("--years", type=int, default=20)
            p.add_argument("--first-seed", type=int, default=1)
            p.add_argument("--seeds", type=int, default=50)
            p.add_argument("--threads", type=int, default=2)
        if name == "record":
            p.add_argument("--bench", required=True, help="the folder of <gage>_benchmark_models.nc")
            p.add_argument("--basins", nargs="+", default=BASINS)
            p.add_argument("--modes", nargs="+", default=["uncensored", "censored"])
            p.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    if hasattr(a, "basins"):
        a.basins = [b.zfill(8) for b in a.basins]
    {"run": cmd_run, "answers": cmd_answers, "score": cmd_score, "record": cmd_record, "round": cmd_round}[a.cmd](a)


if __name__ == "__main__":
    main()

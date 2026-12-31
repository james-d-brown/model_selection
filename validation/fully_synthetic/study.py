"""C11 fully synthetic demo, group A: realizations through the released
pipeline, known answers on demand for the final sets reached, and the score.

  python -m validation.fully_synthetic.study run     --out DIR [--basins ...] [--seeds 1 2] [--years 20]
                                             [--modes uncensored censored] [--starts linear nonlinear nonlinear_oracle cmi cmi_exact] [--workers 4]
  python -m validation.fully_synthetic.study answers --out DIR [--workers 4]
  python -m validation.fully_synthetic.study score   --out DIR

run      one realization per (basin, seed, years, mode, start tier): the construction's flows for `years` water years
         (seed = the realization's seed and the pipeline's), the pipeline as in the semi-synthetic runs
         (validation.c11.semi_synthetic.config), the cascade started in each tier asked for (--starts: linear,
         nonlinear, cmi; SelectionConfig.cascade_start; nonlinear_oracle: the nonlinear start with the true
         conditional means in the nonlinear tier's acceptance test, for the commission pass). Appends to DIR/runs.csv; finished rows are
         skipped on a rerun.
answers  for every final selection reached: each formulation's contribution on its own tier's scale (ondemand.py:
         a member on the tier that accepted it, given the other members; a formulation outside the selection on
         the tier whose last round declined it, given the selection), read from the run's kept result; and the
         same for the faithfulness check on a stable random sample of the selections (--faithfulness-share).
         Cached in DIR/answer_cache.json; computed once, reused by every realization that needs it.
score    DIR/realizations.csv (one row per realization: correct end point, false negatives and false positives with
         their sizes, each formulation's scoring tier, each member selected or not), DIR/summary.csv (rates by
         basin, mode, start tier, years), DIR/faithfulness_pairs.csv and DIR/faithfulness_summary.csv;
         the round-level commission scoring (commission.py) from the kept results: commission_realizations.csv and
         commission_summary.csv (first sufficient round, backward pass, R1 round, any round).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback


import numpy as np
import pandas as pd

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
            dates, Q, _ = FF.realization(con, years, seed)
            if np.isfinite(Q).all(axis=1).sum() > SelectionConfig().cmi_max_n:
                raise ValueError("the free-form version's record must not exceed the tier's sample cap")
        else:
            dates, Q = realization(con, years, seed, persistence)
        s = lambda i: pd.Series(Q[:, i], index=dates)
        data = BasinData(gage=g, formulations={n: s(i) for i, n in enumerate(con.series) if i > 0}, obs=s(0))
        tier_start, oracle = START[start], None
        if tier_start == "nonlinear":
            # the nonlinear start (C11): the method's own search measures its regressions' inaccuracy against the
            # true conditional means; the oracle search uses them in the acceptance test (oracle_means.py)
            from validation.fully_synthetic.oracle_means import FSOracle
            oracle = FSOracle(con, dates, Q, mode="replace" if start == "nonlinear_oracle" else "measure")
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


COLUMNS = KEY + ["construction", "generator", "selected", "committed_tier", "error", "minutes", "peak_gb"]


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
        done.append((r, sel, O.scoring_tiers(res, Construction(r.basin).series[1:])))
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
    if os.path.exists(os.path.join(a.out, "runs.csv")):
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
    if len(t) and t.unsettled.astype(bool).any():
        print("NOTE: some sampled answers reached the draw cap with their side of the floor unsettled: "
              + ", ".join(sorted(set(";".join(t.unsettled).split(";")) - {""})))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "answers", "score"):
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
    a = ap.parse_args(argv)
    if hasattr(a, "basins"):
        a.basins = [b.zfill(8) for b in a.basins]
    {"run": cmd_run, "answers": cmd_answers, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()

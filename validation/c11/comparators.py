"""Published practice on C11's semi-synthetic structures (docs/methods.md, Appendix G, G.8): what rules that
select hydrologic models by performance, for a practical purpose, keep on structures whose answer is known.
Reported only, without a pass criterion: the rules answer a different question from the method's.

Rules, each applied once to a realization's whole series (no censoring), on the raw formulations:
- margin: Frame et al. (2025) estimate each model's normalized Nash-Sutcliffe efficiency (NNSE, 1/(2 - NSE))
  from catchment attributes and drop a model from their ensemble when its estimate is more than 0.2 below the
  highest. Here each formulation's NNSE is estimated from the record.
- best: the formulation with the highest NNSE (Frame et al. compare their ensemble with the best model).
- equivalent_q, equivalent_inv_q: Knoben et al. (2025). The best formulation has the highest Kling-Gupta
  efficiency (Gupta et al., 2009) over the record; every formulation whose efficiency is not below the 5th
  percentile of the best's bootstrap distribution is kept. The distribution comes from the gumboot package's
  bootjack (Clark et al., 2021), run as published in R (gumboot_p05.R): 1,000 resamples of water years from
  October, with its default data rules (at least 100 days with flow above zero in a year, at least 10 years).
  When bootjack cannot apply them, the realization is excluded and has no set (Knoben et al. left out such
  basins).
  equivalent_inv_q repeats it on the reciprocal of flow, with 1% of the mean observed flow added to the
  observed and simulated flows. Knoben et al.'s next step, the fewest models that cover every basin of a large
  domain, needs many basins and is not applied.
- pic: partial informational correlation (Sharma and Mehrotra, 2014), implemented from the papers in pic.py:
  stepwise selection with the authors' randomization test (the observations the response, the formulations the
  candidate predictors), with the method's seasonal phase given as predictors identified beforehand. Its
  randomization test treats the samples as independent, so it is applied to the full record (pic) and to days
  one dependence lag apart, as in the free-form tier (pic_spaced): the two bracket its behaviour.

The performance rules score only the structures whose formulations simulate the total flow (STRUCTURES); pic
scores every structure (PIC_STRUCTURES), because its predictors need not simulate the same variable. Each realization
(basin, seed, record length, structure, step) is rebuilt (structures.structure reproduces it
exactly), or read from the series the harness kept. Usage: python -m validation c11_comparators [--root ROOT]
[--workers N] [--rules performance|pic] (in the container: it runs the model and R) writes, beside runs.csv,
comparators.csv (the performance rules, the default) or comparators_pic.csv (pic), one row per realization and
rule; --summary writes comparators_summary.csv from whichever of the two exist, and the contingency scores of
every rule and the method (validation.c11.contingency): contingency_realizations.csv, contingency_summary.csv and,
where difficulty.csv exists, contingency_method.csv.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd

MARGIN = 0.2
# The structures whose formulations simulate the total flow (docs/methods.md, G.8): fractional members simulate
# single flow components, which the rules do not address, and in the all-null structure every rule keeps at
# least one formulation by definition.
STRUCTURES = ("one_informative", "composites", "near_copies", "shared_errors")
PIC_STRUCTURES = ("one_informative", "fractional", "composites", "near_copies", "shared_errors", "all_null")
RULES = ("margin", "best", "equivalent_q", "equivalent_inv_q")
PIC_RULE = "pic"
PIC_SPACED = "pic_spaced"          # the same rule on days one dependence lag apart (G.8)
PIC_RULES = (PIC_RULE, PIC_SPACED)
OUTPUTS = {"performance": "comparators.csv", "pic": "comparators_pic.csv"}
COLUMNS = ["basin", "seed", "years", "structure", "step", "rule", "kept", "members", "redundant",
           "best", "threshold", "note", "error", "trace"]
KEY = ["basin", "seed", "years", "structure", "step"]
R_SCRIPT = os.path.join(os.path.dirname(__file__), "gumboot_p05.R")


def nse(obs, sim):
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    return float(1.0 - np.sum((sim - obs) ** 2) / np.sum((obs - obs.mean()) ** 2))


def nnse(obs, sim):
    """The normalized Nash-Sutcliffe efficiency, 1 / (2 - NSE)."""
    return 1.0 / (2.0 - nse(obs, sim))


def kge(obs, sim):
    """Kling-Gupta efficiency (Gupta et al., 2009): 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2), with r
    the correlation, alpha the ratio of standard deviations and beta the ratio of means (simulated over
    observed)."""
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    r = float(np.corrcoef(obs, sim)[0, 1])
    alpha = float(np.std(sim) / np.std(obs))
    beta = float(np.mean(sim) / np.mean(obs))
    return float(1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def gumboot_p05(dates, obs, sim, seed):
    """(p05, None) from gumboot's bootjack, or (None, its error message)."""
    with tempfile.TemporaryDirectory() as d:
        inp, out = os.path.join(d, "in.csv"), os.path.join(d, "out.csv")
        pd.DataFrame({"date": pd.DatetimeIndex(dates).strftime("%Y-%m-%d"), "obs": obs, "sim": sim}).to_csv(
            inp, index=False)
        run = subprocess.run(["Rscript", R_SCRIPT, inp, out, str(int(seed))], capture_output=True, text=True)
        if run.returncode != 0 or not os.path.exists(out):
            return None, (run.stderr or run.stdout).strip()[-400:]
        res = pd.read_csv(out)
    if "error" in res.columns:
        return None, str(res["error"].iloc[0])
    row = res[res["GOF_stat"].astype(str) == "KGE"] if "GOF_stat" in res.columns else res
    p = float(row["p05"].iloc[0])
    return (None, "bootjack returned no 5th percentile") if not np.isfinite(p) else (p, None)


def apply_rules(dates, obs, forms, seed, p05=gumboot_p05):
    """{rule: (kept, best, threshold, note)} for one realization. forms: {name: simulated flows}."""
    obs = np.asarray(obs, float)
    out = {}
    n = {f: nnse(obs, s) for f, s in forms.items()}
    top = max(n.values())
    out["margin"] = (sorted(f for f in forms if n[f] >= top - MARGIN), max(n, key=n.get), top - MARGIN, None)
    out["best"] = ([max(n, key=n.get)], max(n, key=n.get), top, None)
    for rule, transform in (("equivalent_q", None), ("equivalent_inv_q", "inverse")):
        if transform is None:
            o, sims = obs, {f: np.asarray(s, float) for f, s in forms.items()}
        else:
            eps = 0.01 * float(np.mean(obs))
            o, sims = 1.0 / (obs + eps), {f: 1.0 / (np.asarray(s, float) + eps) for f, s in forms.items()}
        k = {f: kge(o, s) for f, s in sims.items()}
        best = max(k, key=k.get)
        p, err = p05(dates, o, sims[best], seed)
        if p is None:
            out[rule] = (None, best, None, f"no set: {err}")
        else:
            out[rule] = (sorted(f for f in forms if k[f] >= p), best, p, None)
    return out


def pic_rule(obs, forms, seed, dates=None):
    """{"pic": (kept, best, threshold, note)}: the selection, the first step's best candidate, the last step's
    95th percentile, and the steps as JSON. dates: the samples' dates; the method's seasonal phase on them is
    given as predictors identified beforehand (G.8), None for none."""
    from validation.c11 import pic
    from model_selection.preprocessing.seasonal import seasonal_phase
    given = None if dates is None else seasonal_phase(pd.DatetimeIndex(dates))
    sel, trace = pic.stepwise(obs, forms, np.random.default_rng(seed), given=given)
    return {PIC_RULE: (sorted(sel), trace[0]["best"] if trace else None, trace[-1]["threshold"] if trace else None,
                       json.dumps([{k: (round(v, 6) if isinstance(v, float) else v) for k, v in t.items()}
                                   for t in trace]))}


def spaced_days(dates, obs, forms, rng):
    """(rows, dependence lag): days at least one dependence lag apart, as the free-form tier uses (docs/methods.md,
    Dependence between samples): the lag is the largest Politis decorrelation lag across the formulations and the
    observations, each as the method analyses them, minus its fit on the seasonal phase, and the days are a
    systematic sample from a random start (the pipeline's own functions)."""
    from model_selection.pipeline.shared import max_decorrelation_lag
    from model_selection.preprocessing.transforms import dependence_series
    from model_selection.statistics.significance.block_length import DEFAULT_RUN_LENGTH
    from model_selection.statistics.significance.resampling import grid_subsample
    idx = pd.DatetimeIndex(dates)
    series = {k: dependence_series(np.asarray(v, float), index=idx, seasonal=True) for k, v in forms.items()}
    series["observations"] = dependence_series(np.asarray(obs, float), index=idx, seasonal=True)
    lag, _ = max_decorrelation_lag(series, DEFAULT_RUN_LENGTH)
    t = ((idx - idx[0]) / pd.Timedelta(days=1)).to_numpy(float)
    rows, _, _, _ = grid_subsample(t, 1.0, float(lag), len(t), rng, at_lag_spacing=True)
    return rows, int(lag)


def realization_rows(data, ans, seed, p05=gumboot_p05, rules="performance", rng_key=()):
    """Rows (without the key) for one realization. rules: "performance" (margin, best, the equivalent sets) or
    "pic". rng_key: integers added to the seed of pic's rearrangements, so that realizations differ."""
    forms = {f: s.to_numpy() for f, s in data.formulations.items()}
    keep = np.isfinite(data.obs.to_numpy()) & np.all([np.isfinite(v) for v in forms.values()], axis=0)
    dates = data.obs.index[keep]
    obs = data.obs.to_numpy()[keep]
    forms = {f: v[keep] for f, v in forms.items()}
    members = set(ans.get("members") or [])
    rows = []
    if rules == "pic":
        # the full record, and days one dependence lag apart (G.8): the two bracket the rule's behaviour
        res = pic_rule(obs, forms, [int(seed), *rng_key], dates)
        rows_, lag = spaced_days(dates, obs, forms, np.random.default_rng([int(seed), *rng_key, 1]))
        kept_, best_, thr_, steps_ = pic_rule(obs[rows_], {f: v[rows_] for f, v in forms.items()},
                                              [int(seed), *rng_key, 2], dates[rows_])[PIC_RULE]
        res[PIC_SPACED] = (kept_, best_, thr_, json.dumps({"dependence_lag": lag, "samples": int(len(rows_)),
                                                           "steps": json.loads(steps_)}))
    else:
        res = apply_rules(dates, obs, forms, seed, p05)
    for rule, (kept, best, thr, note) in res.items():
        rows.append({"rule": rule, "kept": None if kept is None else ";".join(kept),
                     "members": None if kept is None else ";".join(sorted(members & set(kept))),
                     "redundant": None if kept is None else ";".join(sorted(set(kept) - members)),
                     "best": best, "threshold": thr, "note": note})
    return rows


def task(t):
    """Batch task, t = (basin, realizations, opts): the realizations of one basin and structure. Each finished
    realization is logged."""
    from validation.c11 import difficulty as D
    from validation.c11.structures import structure
    from validation.truth import Basin
    basin, reals, opts = t
    b, out = None, []
    sizes = json.loads(opts["sizes"][basin])
    for r in reals:
        key = {k: r[k] for k in KEY}
        try:
            stem = f"{opts['keep']}/{basin}/s{r['seed']}_y{r['years']}"
            kept = [f"{stem}_{m}_{r['structure']}_{r['step']}.series.npz" for m in ("uncensored", "censored")]
            kept = [p for p in kept if os.path.exists(p)]
            if kept:
                data = D.load_series(kept[0])
                _, ans = None, None
            else:
                b = b or Basin(opts["exe"], opts["runs"], opts["daily"], basin)
                data, ans = structure(b, int(r["seed"]), r["structure"], years=int(r["years"]), step=int(r["step"]),
                                      sizes=sizes)
            if ans is None:
                ans = {"members": [m for m in str(r["members"]).split(";") if m and m != "nan"]}
            rng_key = (int(basin), int(r["years"]), PIC_STRUCTURES.index(r["structure"]), int(r["step"]))
            rows = realization_rows(data, ans, int(r["seed"]), rules=opts.get("rules", "performance"),
                                    rng_key=rng_key)
            out.extend({**key, **x} for x in rows)
            logging.getLogger(__name__).info(
                f"realization done: {r['structure']} seed {r['seed']} step {r['step']}: "
                + "; ".join(f"{x['rule']} kept {x['kept']}" for x in rows))
        except Exception as e:                              # recorded, the other realizations go on
            import traceback
            out.append({**key, "error": repr(e), "trace": traceback.format_exc()[-800:]})
    return out


def _has(cell, name):
    return isinstance(cell, str) and name in cell.split(";")


def _names(cell):
    """The formulations in a ;-joined cell; a missing cell (an empty selection, as CSV reads it) holds none."""
    return set(x for x in str(cell).split(";") if x and x != "nan") if isinstance(cell, str) else set()


def summary(table, runs):
    """One row per record length, structure, rule and basin (and 'all' basins): realizations with a set, realizations excluded
    (the rule's published data requirements not met), and the rates at which the rule returns a correct set,
    keeps every member, drops a member, keeps a formulation that adds nothing given the members, keeps both of
    two near-copies, and keeps the composite while dropping one of its parts. The performance rules are scored
    on STRUCTURES, pic on PIC_STRUCTURES."""
    d = table[table.error.isna()].copy()
    d = d[(d.rule.isin(RULES) & d.structure.isin(STRUCTURES)) | (d.rule.isin(PIC_RULES) & d.structure.isin(PIC_STRUCTURES))]
    d["basin"] = d.basin.astype(str).str.zfill(8)
    # fillna before astype: from pandas 3, astype(str) keeps a missing value missing (the all-null structure's)
    first = runs.drop_duplicates(KEY).set_index(KEY)
    mem = first["members"].fillna("").astype(str).to_dict()
    sets = ({k: [set(x) for x in json.loads(v)] for k, v in first["correct_sets"].dropna().astype(str).items()}
            if "correct_sets" in first else {})
    rows = []
    d["years"] = d.years.astype(int)
    groups = list(d.groupby(["years", "structure", "rule", "basin"])) + [((y, s, r, "all"), g) for (y, s, r), g in
                                                                         d.groupby(["years", "structure", "rule"])]
    for (years, st, rule, b), g in groups:
        none = g.note.astype(str).str.startswith("no set")
        excluded = int(none.sum())
        g = g[~none]
        n = len(g)
        if n == 0:
            rows.append({"years": years, "structure": st, "rule": rule, "basin": b, "realizations": 0,
                         "excluded": excluded})
            continue
        keys = [tuple(r[k] for k in KEY) for _, r in g.iterrows()]
        members = [_names(mem.get(k, "")) for k in keys]
        kept = [_names(k) for k in g.kept]
        correct = [any(k == s for s in sets[key]) for key, k in zip(keys, kept) if key in sets]
        row = {"years": years, "structure": st, "rule": rule, "basin": b, "realizations": n, "excluded": excluded,
               "correct_set": float(np.mean(correct)) if correct else None,
               "keeps_every_member": float(np.mean([m <= k for m, k in zip(members, kept)])) if any(members) else None,
               "drops_a_member": float(np.mean([bool(m - k) for m, k in zip(members, kept)])) if any(members) else None,
               "keeps_a_redundant": float(np.mean([bool(k - m) for m, k in zip(members, kept)])),
               "mean_kept": float(np.mean([len(k) for k in kept]))}
        if st == "near_copies":
            row["keeps_both_copies"] = float(np.mean([{"S_i", "S_i_copy"} <= k for k in kept]))
        if st == "composites":
            row["keeps_composite_drops_a_part"] = float(np.mean([("B" in k) and bool(m - k)
                                                                 for m, k in zip(members, kept)]))
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    import argparse
    from model_selection.batch import read, run_tasks
    from validation.c11.semi_synthetic import COLUMNS as RUN_COLUMNS
    from validation.small_scale_study import EXE, paths
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=os.environ.get("ROOT", "/work"))
    ap.add_argument("--exe", default=EXE)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--rules", choices=tuple(OUTPUTS), default="performance",
                    help="performance: margin, best and the equivalent sets (comparators.csv); pic: partial "
                         "informational correlation (comparators_pic.csv)")
    ap.add_argument("--summary", action="store_true",
                    help="write comparators_summary.csv from comparators.csv and comparators_pic.csv")
    a = ap.parse_args(argv)
    p = paths(a.root)
    out_csv = os.path.join(p["c11"], OUTPUTS[a.rules])
    runs = read(os.path.join(p["c11"], "runs.csv"), RUN_COLUMNS)
    runs = runs[runs.error.isna()].copy()
    runs["basin"] = runs.basin.astype(str).str.zfill(8)
    if a.summary:
        path = os.path.join(p["c11"], "comparators_summary.csv")
        tables = [read(os.path.join(p["c11"], f), COLUMNS) for f in OUTPUTS.values()
                  if os.path.exists(os.path.join(p["c11"], f))]
        table = pd.concat(tables, ignore_index=True)
        summary(table, runs).to_csv(path, index=False)
        print(f"wrote {path}", flush=True)
        from validation.c11 import contingency
        from validation.c11.difficulty import COLUMNS as DIFFICULTY_COLUMNS
        dpath = os.path.join(p["c11"], "difficulty.csv")
        difficulty = read(dpath, DIFFICULTY_COLUMNS) if os.path.exists(dpath) else None
        for out in contingency.write(p["c11"], runs, table, difficulty):
            print(f"wrote {out}", flush=True)
        return
    reals = runs[runs.structure.isin(STRUCTURES if a.rules == "performance" else PIC_STRUCTURES)].drop_duplicates(KEY)
    sz = read(p["sizes"], ["basin", "sizes", "margins", "minutes", "error", "trace"])
    opts = dict(exe=a.exe, runs=p["runs"], daily=p["daily"], sizes=dict(zip(sz.basin.astype(str).str.zfill(8), sz["sizes"])),
                keep=os.path.join(p["c11"], "results"), rules=a.rules)
    # one task per basin and structure, so that every worker is used (a basin has six structures)
    tasks = [(b, g.to_dict("records"), opts) for (b, _), g in reals.groupby(["basin", "structure"])]
    if os.path.exists(out_csv):
        os.remove(out_csv)
    print(f"C11 comparators ({a.rules}): {len(reals)} realizations in {len(tasks)} tasks", flush=True)
    run_tasks(tasks, task, out_csv, COLUMNS, a.workers, lambda r: f"{r['basin']} {r['structure']} comparators",
              name=lambda t: f"{t[0]} {t[1][0]['structure']}", task_row=lambda t: {"basin": t[0]})


if __name__ == "__main__":
    main()

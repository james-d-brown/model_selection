"""C11 on the fully synthetic structures: the linear tier's search, the full pipeline as the method runs it
(docs/methods.md, G.6, C11: Fully synthetic test, the linear tier). Each run builds one FS structure
(fs_structures.fs_structure) and runs the pipeline exactly as the semi-synthetic runs do
(validation.c11.semi_synthetic: the same configuration, censoring and scoring), so the two are scored alike: the
first round whose selected set carries all the information, the backward pass, and the final set
(validation.c11.scoring reads the kept results).

The sizes of the additive errors come from the semi-synthetic structures (python -m validation fs_sizes writes
them to setup/fs_sizes.csv; the copy in the repository, validation/synthetic/data/fs_sizes.csv, is what the runs read,
so they need no setup); the near-copy's error is 0.1 and 1 times the FS observations' measurement error (as the semi-synthetic
near-copy, NEAR_COPY_FRACTIONS). The record is the given number of complete water years of synthetic dates.

Usage (in the container): python -m validation c11_fs [--years 20] [--first-seed 1] [--seeds 1] [--workers 3]
[--structures ...] [--modes ...]; writes selection_output/small_scale_study/c11_fully_synthetic/runs.csv and
results/<basin>/s<seed>_y<years>_<mode>_<structure>_<step>.json.gz, and the scoring summary.

Not yet here (later, without rerunning these): the nonlinear tier's search with the oracle, the free-form tier's
search on the discrete structures, and the exact contributions that fix the unlimited-data answer for the
omission score; until then the final set is scored against the members, as in the semi-synthetic runs.
"""
from __future__ import annotations

import json
import os
import time
import traceback
import warnings

import pandas as pd

from validation.c11.semi_synthetic import COLUMNS, KEY, ans_json, config, score

SIZES_CSV = os.path.join(os.path.dirname(__file__), "data", "fs_sizes.csv")
from validation.c11.structures import NEAR_COPY_FRACTIONS
from validation.synthetic.fs_structures import STRUCTURES

NEAR_COPY_STEPS = (0, 1)
STUDY_DIR = "c11_fully_synthetic"


def record_dates(years: int) -> pd.DatetimeIndex:
    """`years` complete water years of synthetic daily dates, from 1 October 1980."""
    return pd.date_range("1980-10-01", f"{1980 + years}-09-30", freq="D")


def run_task(task):
    """One FS run (basin, seed, years, mode, structure, step, opts): the row of runs.csv, the result kept."""
    basin, seed, years, mode, name, step, opts = task
    warnings.simplefilter("ignore")
    t0 = time.time()
    row = {"basin": basin, "seed": seed, "years": years, "mode": mode, "structure": name, "step": step}
    try:
        import gzip
        from model_selection.parallel import set_workers
        from model_selection.pipeline.pooled.pathway import run_pooled_analysis
        from model_selection.pipeline.results import pooled_result_to_dict
        from model_selection.preprocessing.censoring import Censoring
        from validation.synthetic import generator as G
        from validation.synthetic.fs_structures import fs_structure
        set_workers(opts.get("threads", 1))
        bt = G.load_types()[basin]
        sizes = dict(json.loads(opts["sizes"][basin]))
        sizes["near_copy_sd"] = [f * bt.obs_log_sd for f in NEAR_COPY_FRACTIONS]
        data, ans = fs_structure(bt, record_dates(int(years)), int(seed), name, step=int(step), sizes=sizes)
        ans = {k: v for k, v in ans.items() if not k.startswith("_")}
        res = run_pooled_analysis(data, config(int(seed), opts.get("threads", 1)),
                                  censoring=Censoring(0.9) if mode == "censored" else None)
        final = set(res.selection.selected)
        scored = score(ans, final, res.committed_tier, mode)
        os.makedirs(f"{opts['keep']}/{basin}", exist_ok=True)
        path = f"{opts['keep']}/{basin}/s{seed}_y{years}_{mode}_{name}_{step}.json.gz"
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            json.dump({"answer": ans_json(ans), "result": pooled_result_to_dict(res)}, fh, default=str)
        row.update(committed_tier=res.committed_tier, selected=";".join(sorted(final)),
                   members=";".join(ans["members"]), copy_sd=ans.get("copy_sd"),
                   exchangeable_reported=json.dumps((getattr(res.selection, "classes", None) or {}).get(
                       "exchangeable", {})), **scored)
    except Exception as e:
        row.update(error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-800:])
    row["minutes"] = (time.time() - t0) / 60
    return row


def tasks(basins, first_seed, seeds, years, modes, structures, opts, done=()):
    """The runs to do, one realization (seed) at a time, every structure of a seed before the next seed."""
    out = [(b, s, years, m, st, step, opts)
           for s in range(first_seed, first_seed + seeds) for st in structures for m in modes
           for step in (NEAR_COPY_STEPS if st == "near_copies" else (0,)) for b in basins]
    return [t for t in out if tuple(str(x) for x in t[:6]) not in done]


def main(argv=None):
    import argparse
    from model_selection.batch import done_keys, read, run_tasks
    from validation.c11 import semi_synthetic as S
    from validation.small_scale_study import BASINS, YEARS, paths
    ap = argparse.ArgumentParser(prog="python -m validation c11_fs", description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=os.environ.get("ROOT", "/work"))
    ap.add_argument("--basins", default=",".join(BASINS))
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--years", type=int, default=YEARS, help="complete water years of synthetic dates")
    ap.add_argument("--structures", nargs="+", default=list(STRUCTURES), choices=list(STRUCTURES))
    ap.add_argument("--modes", nargs="+", default=["uncensored", "censored"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--sizes", default=SIZES_CSV, help="the FS sizes (default: the repository's copy)")
    a = ap.parse_args(argv)
    p = paths(a.root)
    sizes_csv = a.sizes
    if not os.path.exists(sizes_csv):
        raise SystemExit(f"{sizes_csv} not found: run python -m validation fs_sizes and copy its output there")
    sz = pd.read_csv(sizes_csv, dtype={"basin": str})
    sizes = {b.zfill(8): json.dumps({"fractional_rho": json.loads(f), "shared_rho": json.loads(s)})
             for b, f, s in zip(sz.basin, sz.fractional_rho, sz.shared_rho)}
    basins = a.basins.split(",")
    missing = [b for b in basins if b not in sizes]
    if missing:
        raise SystemExit(f"no FS sizes for {missing}: run python -m validation fs_sizes for them")
    out_dir = os.path.join(p["out"], STUDY_DIR)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "runs.csv")
    opts = dict(threads=a.threads, sizes=sizes, keep=os.path.join(out_dir, "results"))
    todo = tasks(basins, a.first_seed, a.seeds, a.years, a.modes, a.structures, opts,
                 done_keys(out, COLUMNS, KEY))
    print(f"C11 fully synthetic, linear tier's search: {a.years}-year records; basins {', '.join(basins)}; "
          f"realizations {a.first_seed} to {a.first_seed + a.seeds - 1}; {len(todo)} runs to do", flush=True)
    label = lambda b, s, m, st, step: f"FS {b} seed {s} {m} {st} step {step}"
    run_tasks(todo, run_task, out, COLUMNS, a.workers,
              lambda r: label(r["basin"], r["seed"], r["mode"], r["structure"], r["step"]),
              name=lambda t: label(t[0], t[1], t[3], t[4], t[5]), task_row=lambda t: dict(zip(KEY, t[:6])),
              log_path=lambda t: os.path.join(opts["keep"], t[0], f"s{t[1]}_y{t[2]}_{t[3]}_{t[4]}_{t[5]}.log"))
    S.summarize(read(out, COLUMNS))
    from validation.c11.scoring import main as rounds
    rounds([opts["keep"]])


if __name__ == "__main__":
    main()

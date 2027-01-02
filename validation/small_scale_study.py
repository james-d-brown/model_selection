"""The small-scale study (Appendix G): a demonstration, centred on C11, that the selection pipeline as
released recovers the minimal set of formulations with few errors of commission or omission. It is not the
full study: its counts are too small for G.9's pass criteria, so every rate is reported with its exact
binomial interval.

Basins (G.4): two favourable (01139000, 03140000), one moderate (07060710) and two hard but realistic
(11124500, intermittent; 12447390, snowmelt and long memory). Records of 20 years, daily.

Layout. ROOT holds camels_data (read only) and selection_output, where this study writes:
  ROOT/camels_data/basin_timeseries_v1p2_metForcing_obsFlow.zip      CAMELS forcing and USGS flow
  ROOT/camels_data/basin_timeseries_v1p2_modelOutput_nldas.zip       CAMELS SAC-SMA calibration runs
  ROOT/selection_output/small_scale_study/
      setup/sacsma_runs/          each basin's selected calibration run (select_runs), with runs.csv
      setup/c11_sizes.csv         each basin's error sizes and members for C11's structures
      c11_semi_synthetic/runs.csv one row per pipeline run (all basins)
      c11_semi_synthetic/results/<basin>/s<seed>_y<years>_<mode>_<structure>_<step>.json.gz
                                  each run's whole result, for scoring C11 round by round, and .log, the
                                  run's log (each round, its tier and outcome, and any error)
      c11_semi_synthetic/summary.txt  the final sets, by structure and mode
      c11_semi_synthetic/scores.csv, scores.txt  C11's measures round by round (validation.c11.scoring)
      c11_fully_synthetic/runs.csv, results/, rounds/, answer_cache.json, realizations.csv, summary.csv,
                                  commission_*.csv, faithfulness_*.csv, rf_summary.csv, round_summary.csv
                                  C11's fully synthetic test
                                  (validation.fully_synthetic.study): the realizations, their known answers
                                  and the scores
      setup/persistence_check.csv  the three constructions of the persistent errors against each component
      logs/<step>_<time>.log      everything printed by each invocation

Steps (python -m validation small_scale_study STEP ...; in the container, docker compose up STEP, see
docker/README.md):
  setup     select each basin's calibration run, check the model build against CAMELS, choose C11's
            error sizes. Run once; it resumes.
  pilot     C11 on the two hard basins, one realization: the timing pilot. Its runs count towards wave 1.
  c11       C11's semi-synthetic waves: --first-seed N --seeds K (one realization per seed and basin).
  persistence whether the persistent errors persist as their components do: the former AR(1)s, the
            components' own e-folding times and the components' correlograms (validation.persistence).
  fs        C11's fully synthetic test on the committed constructions (validation.fully_synthetic):
            --first-seed N --seeds K realizations per basin, record, mode and start tier (--fs-starts), each
            search followed by RF's round; R2's fixed round on the same realizations, for each start's tier and
            version; then the known answers of the final selections and the scores. It refuses constructions that no
            longer match the code that builds them.
  summary   the rates so far, printed and written to summary.txt, and C11's measures round by round
            (scores.txt).
Every step resumes where it stopped. Stopping a step (docker compose stop STEP) ends its runs in
progress and keeps the finished ones.
"""
from __future__ import annotations

import argparse
import datetime
import os
import sys

STUDY = "small_scale_study"
BASINS = ["01139000", "03140000", "07060710", "11124500", "12447390"]
PILOT_BASINS = ["11124500", "12447390"]
NEAR_COPY_STEPS = [0, 1]
YEARS = 20
DAILY_ARCHIVE = "basin_timeseries_v1p2_metForcing_obsFlow.zip"
MODEL_ARCHIVE = "basin_timeseries_v1p2_modelOutput_nldas.zip"
EXE = os.environ.get("SACSMA_EXE", "/opt/sacsma/Snow17SacUH")


class _Tee:
    """Writes to the console and to a log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


def paths(root: str) -> dict:
    out = os.path.join(root, "selection_output", STUDY)
    camels = os.path.join(root, "camels_data")
    return {"daily": os.path.join(camels, DAILY_ARCHIVE), "model": os.path.join(camels, MODEL_ARCHIVE),
            "out": out, "setup": os.path.join(out, "setup"), "runs": os.path.join(out, "setup", "sacsma_runs"),
            "sizes": os.path.join(out, "setup", "c11_sizes.csv"), "c11": os.path.join(out, "c11_semi_synthetic"),
            "fs": os.path.join(out, "c11_fully_synthetic"),
            "logs": os.path.join(out, "logs")}


def _require(path, what):
    if not os.path.exists(path):
        raise SystemExit(f"{what} not found: {path}")


def setup(p, a):
    from validation.c11 import semi_synthetic as S
    from model_selection.batch import done_keys, run_tasks
    from validation.sacsma.model import check
    from validation.select_runs import select
    _require(p["daily"], "CAMELS forcing and flow archive")
    _require(a.exe, "SAC-SMA executable")
    have = [b for b in a.basins if os.path.exists(os.path.join(p["runs"], "runs.csv"))
            and any(f.startswith(b + "_") and f.endswith("_model_output.txt") for f in os.listdir(p["runs"]))]
    todo = [b for b in a.basins if b not in have]
    if todo:
        _require(p["model"], "CAMELS model-output archive")
        print(f"selecting the CAMELS calibration runs of {', '.join(todo)}", flush=True)
        select(p["model"], todo, p["runs"])
    print("model build against CAMELS (flow NSE near 1 and mean ratio near 1 expected):", flush=True)
    for b in a.basins:
        check(a.exe, p["runs"], b, p["daily"])
    cols = ["basin", "sizes", "margins", "minutes", "error", "trace"]
    done = done_keys(p["sizes"], cols, ["basin"])
    opts = dict(exe=a.exe, runs=p["runs"], daily=p["daily"])
    run_tasks([(b, YEARS, opts) for b in a.basins if (b,) not in done], S.prepare_basin, p["sizes"], cols,
              a.workers, lambda r: f"{r['basin']} error sizes")


SLOW_FIRST = ["shared_errors", "fractional", "near_copies", "composites", "one_informative", "all_null"]
"""The structures in the order of their cost in the pilot (December 2026), slowest first: used where no
run of a structure and mode has finished yet."""


def longest_first(tasks: list, done) -> list:
    """The tasks one realization (seed) at a time, in increasing seed, so that every structure of a seed is
    finished before the next seed starts: however many seeds are asked for, the runs done so far are always
    complete realizations, and the rate per realization gives a fair time to finish. Within a seed, in
    decreasing order of expected minutes, so that the long runs start while every worker is free and the
    short ones fill the end (longest-processing-time scheduling; Graham, 1969). A task's expected minutes are
    the median of the finished runs of its structure and mode (done: runs.csv); a structure and mode with no
    finished run comes first within its seed, in SLOW_FIRST's order, uncensored before censored (the slower
    in the pilot)."""
    ok = done[done.error.isna()] if len(done) else done
    median = ok.groupby(["structure", "mode"]).minutes.median().to_dict() if len(ok) else {}

    def key(t):
        seed, st, m = t[1], t[4], t[3]
        known = median.get((st, m))
        rank = SLOW_FIRST.index(st) if st in SLOW_FIRST else len(SLOW_FIRST)
        return (seed,) + ((0, rank, m != "uncensored") if known is None else (1, -float(known), rank))
    return sorted(tasks, key=key)


def c11(p, a, basins, first_seed, seeds):
    from validation.c11 import semi_synthetic as S
    from model_selection.batch import done_keys, read, run_tasks
    _require(p["sizes"], "C11's error sizes (run the setup step first)")
    sz = read(p["sizes"], ["basin", "sizes", "margins", "minutes", "error", "trace"])
    sz = sz[sz.error.isna()]
    missing = [b for b in basins if b not in set(sz.basin)]
    if missing:
        raise SystemExit(f"no error sizes for {missing}: run the setup step first")
    os.makedirs(p["c11"], exist_ok=True)
    out = os.path.join(p["c11"], "runs.csv")
    opts = dict(exe=a.exe, runs=p["runs"], daily=p["daily"], threads=a.threads,
                sizes=dict(zip(sz.basin, sz["sizes"])), margins=dict(zip(sz.basin, sz["margins"])),
                keep=os.path.join(p["c11"], "results"), difficulty=a.difficulty)
    done = done_keys(out, S.COLUMNS, S.KEY)
    years = a.years
    structures = list(a.structures)
    if not years and "all_null" in structures:
        # the all-null structure is built from N0, which needs water years outside the record (G.5.2)
        structures.remove("all_null")
        print("the full record: the all-null structure is not run, and fractional and shared errors are built "
              "without N0 (G.5.2)", flush=True)
    tasks = [(b, s, years, m, st, step, opts)
             for s in range(first_seed, first_seed + seeds) for m in a.modes for st in structures
             for step in (NEAR_COPY_STEPS if st == "near_copies" else [0]) for b in basins
             if (b, str(s), str(years), m, st, str(step)) not in done]
    tasks = longest_first(tasks, read(out, S.COLUMNS))
    print(f"C11 semi-synthetic: {f'{years}-year records' if years else 'the full record'}; "
          f"basins {', '.join(basins)}; realizations {first_seed} to "
          f"{first_seed + seeds - 1}; {len(tasks)} runs to do", flush=True)
    label = lambda b, s, m, st, step: f"{b} seed {s} {m} {st} step {step}"
    run_tasks(tasks, S.run_task, out, S.COLUMNS, a.workers,
              lambda r: label(r["basin"], r["seed"], r["mode"], r["structure"], r["step"]),
              name=lambda t: label(t[0], t[1], t[3], t[4], t[5]),
              task_row=lambda t: dict(zip(S.KEY, t[:6])),
              log_path=lambda t: os.path.join(opts["keep"], t[0], f"s{t[1]}_y{t[2]}_{t[3]}_{t[4]}_{t[5]}.log"))
    summary(p, a)


def _ensure_runs(p, basins):
    """Select the CAMELS calibration runs of any basin that has none yet (as setup does)."""
    from validation.select_runs import select
    have = os.listdir(p["runs"]) if os.path.isdir(p["runs"]) else []
    todo = [b for b in basins if not any(f.startswith(b + "_") and f.endswith("_model_output.txt") for f in have)]
    if todo:
        _require(p["model"], "CAMELS model-output archive")
        print(f"selecting the CAMELS calibration runs of {', '.join(todo)}", flush=True)
        select(p["model"], todo, p["runs"])


def persistence(p, a):
    """Which construction of the persistent errors persists as its component does: the waves' former AR(1)s,
    the components' own e-folding times, or the components' correlograms (validation.persistence.check)."""
    from model_selection.batch import done_keys, run_tasks
    from validation import persistence as P
    _require(p["daily"], "CAMELS forcing and flow archive")
    _ensure_runs(p, a.basins)
    table = os.path.join(p["setup"], "persistence_check.csv")
    done = done_keys(table, list(P.CHECK_COLUMNS), ["gauge"])
    opts = dict(exe=a.exe, runs=p["runs"], daily=p["daily"])
    run_tasks([(b, opts) for b in a.basins if (b,) not in done], P.check_task, table, list(P.CHECK_COLUMNS),
              a.workers, lambda r: f"{r['gauge']} persistence check", name=lambda t: t[0],
              task_row=lambda t: {"gauge": t[0]})


def fully_synthetic(p, a):
    """C11's fully synthetic test: the realizations, then the known answers of the selections reached, then the
    scores (validation.fully_synthetic.study; each part resumes, and answers are cached by the construction's and the
    answer code's fingerprints)."""
    from validation.fully_synthetic import study as FS
    if a.years <= 0:
        raise SystemExit("fs: the fully synthetic records need a length in years (--years > 0)")
    seeds = [str(s) for s in range(a.first_seed, a.first_seed + a.seeds)]
    common = ["--out", p["fs"], "--workers", str(a.workers)]
    FS.main(["run", *common, "--basins", *a.basins, "--seeds", *seeds, "--years", str(a.years),
             "--modes", *a.modes, "--starts", *a.fs_starts, "--threads", str(a.threads)])
    # R2's fixed round (G.5.3, C11): the selection fixed at all the members, on the same realizations, in the tier
    # and version of each start (the free-form version only uncensored)
    from validation.fully_synthetic.construction import Construction
    version = {"linear": ("linear", "method"), "nonlinear": ("nonlinear", "measure"),
               "nonlinear_oracle": ("nonlinear", "oracle"), "cmi": ("cmi", "method"), "cmi_exact": ("cmi", "exact")}
    for g in a.basins:
        members = ",".join(Construction(g).names[1:])
        for m in a.modes:
            for start in a.fs_starts:
                tier, ver = version[start]
                if ver == "exact" and m != "uncensored":
                    continue
                FS.main(["round", *common, "--basin", g, "--tier", tier, "--version", ver, "--given", members,
                         "--mode", m, "--years", str(a.years), "--first-seed", str(a.first_seed),
                         "--seeds", str(a.seeds), "--threads", str(a.threads)])
    FS.main(["answers", *common])
    FS.main(["score", *common])


def summary(p, a):
    import contextlib
    import io
    from validation.c11 import semi_synthetic as S
    from model_selection.batch import read
    out = os.path.join(p["c11"], "runs.csv")
    if not os.path.exists(out):
        print("no C11 runs yet")
        return
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        S.summarize(read(out, S.COLUMNS))
    text = buf.getvalue()
    print(text, end="")
    with open(os.path.join(p["c11"], "summary.txt"), "w") as f:
        f.write(f"C11 semi-synthetic, {datetime.datetime.now():%Y-%m-%d %H:%M}\n{text}")
    from validation.c11.scoring import main as score
    print("\nC11, round by round:")
    score([os.path.join(p["c11"], "results")])


def main(argv=None):
    from validation.c11.structures import STRUCTURES
    ap = argparse.ArgumentParser(prog="python -m validation small_scale_study", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["setup", "pilot", "c11", "fs", "summary", "persistence"])
    ap.add_argument("--root", default=os.environ.get("ROOT", "/work"),
                    help="the folder that holds camels_data and selection_output (default /work, the container's mount)")
    ap.add_argument("--exe", default=EXE, help="the daily SAC-SMA executable (built into the image)")
    ap.add_argument("--basins", default=",".join(BASINS), help="comma-separated gauges (default: the study's five)")
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=1, help="realizations per basin")
    ap.add_argument("--years", type=int, default=YEARS,
                    help=f"c11: the record, the last YEARS complete water years (default {YEARS}); 0: the full "
                         "record, without N0 and the all-null structure (G.5.2)")
    ap.add_argument("--structures", nargs="+", default=list(STRUCTURES), choices=list(STRUCTURES))
    ap.add_argument("--modes", nargs="+", default=["uncensored", "censored"])
    ap.add_argument("--workers", type=int, default=6, help="runs in parallel (one core each)")
    ap.add_argument("--threads", type=int, default=1, help="threads per run")
    ap.add_argument("--fs-starts", nargs="+", default=["linear", "nonlinear", "nonlinear_oracle", "cmi", "cmi_exact"],
                    help="fs: the tiers the cascade starts in (validation.fully_synthetic.study)")
    ap.add_argument("--difficulty", action="store_true",
                    help="c11: also compute each member's diagnostic within the run (validation.c11.difficulty; "
                         "costly, off by default: run c11_difficulty after the runs instead)")
    a = ap.parse_args(argv)
    a.basins = [b.strip().zfill(8) for b in a.basins.split(",") if b.strip()]
    p = paths(a.root)
    os.makedirs(p["logs"], exist_ok=True)
    log = open(os.path.join(p["logs"], f"{a.step}_{datetime.datetime.now():%Y%m%d_%H%M%S}.log"), "w")
    sys.stdout = _Tee(sys.__stdout__, log)
    print(f"{STUDY} {a.step}: root {a.root}, output {p['out']}", flush=True)
    if a.step == "setup":
        setup(p, a)
    elif a.step == "pilot":
        c11(p, a, PILOT_BASINS, 1, 1)
    elif a.step == "c11":
        c11(p, a, a.basins, a.first_seed, a.seeds)
    elif a.step == "fs":
        fully_synthetic(p, a)
    elif a.step == "persistence":
        persistence(p, a)
    else:
        summary(p, a)


if __name__ == "__main__":
    main()

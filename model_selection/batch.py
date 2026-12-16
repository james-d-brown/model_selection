"""Runs of the pooled pathway over many basins, from a run file (YAML), resumable and with progress.

    python -m model_selection.batch RUN_FILE [--root ROOT] [--workers N]

The run file holds every input of the run; paths in it are relative to ROOT (default: the current folder):

    name: nextgen_dec2026              # the output folder's name
    basins: [01139000, 03140000]       # or  basins_file: lists/conus.csv  (a gauge_id column, or one per line)
    model_outputs: model_outputs/{gage}  # each basin's parquet folder (io.parquet)
    start: 1990-10-01
    end: 2020-09-30
    censoring: [null, 0.9]             # each basin is run once per entry: null uncensored, q censored at q
    usgs_cache: usgs_cache             # the USGS record is kept here, one year per file (io.usgs)
    workers: 6                         # runs in parallel, one core each (--workers overrides)
    selection: {seed: 1}               # any SelectionConfig field
    adequacy: {}                       # any AdequacyConfig field
    seasonal: {}                       # any SeasonalConfig field
    output: {assumption_plots: false}  # any OutputConfig field but output_dir

Unknown keys are refused, so a mistyped option cannot silently change a run. Output, under
ROOT/selection_output/<name>/:
    run.yaml                      the run file as run; a resumed run must use the same file
    runs.csv                      one row per basin and censoring setting (uncensored, censored_<q>)
    <gage>/                       the pathway's result files and plots; <gage>_<setting>.log, its log
    summary.csv                   every result across basins, those requiring review first (io.summary)

The USGS token is read from API_USGS_PAT. A rerun skips the runs already done. Stopping the run (docker
stop, or Ctrl+C outside a container) ends the runs in progress and keeps the finished ones, each of which
was recorded as it ended. Each finished run prints one line with the share done, the
time elapsed and an estimate of the time left. The task runner (run_tasks) is shared with the validation
studies (validation/).
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import multiprocessing as mp
import os
import shutil
import signal
import sys
import time
import traceback

import pandas as pd

# ---------------------------------------------------------------------------------------------------
# The task runner. Each task runs in a fresh worker process (spawned; one task per process, so that a task's
# memory is released when it ends). Each finished task's rows are appended at once to the results file
# under fixed columns, with the task's peak memory; a rerun skips the tasks already done (by key). A task
# can log to its own file (the pipeline logs each round, its tier and its outcome). Every few minutes the
# runner prints the tasks in progress, how long each has run and the workers' memory. A worker that ends
# abruptly (killed when memory runs out, for example) is reported: the tasks in progress are recorded with
# that error, the workers are restarted and the run continues. A stop (SIGTERM, as docker stop sends, or
# Ctrl+C) ends the tasks in progress and keeps the finished ones. Failed tasks are retried on the next run.
# ---------------------------------------------------------------------------------------------------


def _init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _peak_gb() -> float | None:
    """This process's peak resident memory, in GB (None where the platform does not report it)."""
    try:
        import resource
    except ImportError:                               # Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2 ** 30 if sys.platform == "darwin" else peak / 2 ** 20


def _call(fn, task, log_path):
    """Run one task in its worker: its log (if any) to log_path; its rows carry its peak memory."""
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        handler = logging.FileHandler(log_path, mode="w")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logging.getLogger().handlers[:] = [handler]
        logging.getLogger().setLevel(logging.INFO)
        logging.getLogger(__name__).info(f"task started in process {os.getpid()}")
    rows = fn(task)
    rows = rows if isinstance(rows, list) else [rows]
    peak = _peak_gb()
    for r in rows:
        r.setdefault("peak_gb", None if peak is None else round(peak, 2))
    if log_path:
        logging.getLogger(__name__).info(f"task finished; peak memory {peak} GB; error {rows[0].get('error')}")
        for h in logging.getLogger().handlers:
            h.close()
    return rows


def _end(pool) -> None:
    """Stop a worker pool now: end its worker processes (tasks in progress are lost), then shut it down."""
    procs = list((getattr(pool, "_processes", None) or {}).values())
    for p in procs:
        p.terminate()
    for p in procs:
        p.join(timeout=10)
    pool.shutdown(wait=False, cancel_futures=True)


def _rss_gb(pids) -> list[float]:
    """Resident memory of the given processes in GB, where /proc reports it (Linux, containers)."""
    out = []
    for pid in pids:
        try:
            with open(f"/proc/{pid}/status") as f:
                kb = next(int(line.split()[1]) for line in f if line.startswith("VmRSS:"))
            out.append(kb / 2 ** 20)
        except (OSError, StopIteration, ValueError):
            pass
    return out


def conform(out: str, columns: list[str]) -> None:
    """Rewrite a results file whose header is not `columns` (a runner whose columns changed between runs)
    under `columns`, keeping every row: a row as wide as the file's header is read by that header, a row as
    wide as `columns` by `columns` (rows appended after the change). Columns new to old rows are left empty.
    The original is kept as OUT.bak."""
    import csv
    if not os.path.exists(out):
        return
    with open(out, newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] == list(columns):
        return
    header, recs = rows[0], []
    for i, r in enumerate(rows[1:], start=2):
        if not r:
            continue
        if len(r) == len(header):
            recs.append(dict(zip(header, r)))
        elif len(r) == len(columns):
            recs.append(dict(zip(columns, r)))
        else:
            raise ValueError(f"{out}, line {i}: {len(r)} fields, neither the header's {len(header)} nor {len(columns)}")
    os.replace(out, out + ".bak")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)
    print(f"{out}: rewritten under the current columns ({len(recs)} rows; original kept as {out}.bak)", flush=True)


def read(out: str, columns: list[str], dtype=None) -> pd.DataFrame:
    if not os.path.exists(out):
        return pd.DataFrame(columns=columns)
    conform(out, columns)
    return pd.read_csv(out, dtype=dtype or {"basin": str, "gage": str}).reindex(columns=columns)


def done_keys(out: str, columns: list[str], key: list[str]) -> set:
    df = read(out, columns)
    if "error" in df:
        df = df[df.error.isna()]
    return set(map(tuple, df[key].astype(str).values.tolist()))


def run_tasks(tasks: list, fn, out: str, columns: list[str], workers: int, describe=lambda row: "",
              name=str, task_row=lambda task: {}, log_path=None, heartbeat_min: float = 10.0) -> None:
    """Run fn on every task in `workers` worker processes, one fresh process per task, appending each
    task's row(s) to the CSV `out` as it finishes, with a progress line (the share done, the time elapsed
    and an estimate of the time left, from the rate at which tasks have finished so far).

    describe(row) names a finished task in its progress line; name(task) names a task in progress;
    task_row(task) gives the key fields of the row recorded for a task whose worker ended abruptly;
    log_path(task), if given, is the file each task logs to. Every heartbeat_min minutes, the tasks in
    progress are printed with how long each has run and the workers' memory."""
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from concurrent.futures.process import BrokenProcessPool
    print(f"{len(tasks)} tasks on {workers} workers", flush=True)
    if not tasks:
        return
    conform(out, columns)                             # appended rows then match the file's header
    t0 = last_beat = time.time()
    # one linear-algebra thread per worker process: spawned workers inherit this environment before they
    # import numpy (the package's own threads are set per task, model_selection.parallel)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    # a stop signal (docker stop sends SIGTERM) is noted and acted on between rows, so that a row being
    # written is never cut short
    stopping = []
    try:
        previous = signal.signal(signal.SIGTERM, lambda *_: stopping.append(True))
    except ValueError:                                # not the main thread: no handler
        previous = None
    n_workers = max(1, min(workers, len(tasks)))
    extra = {"max_tasks_per_child": 1} if sys.version_info >= (3, 11) else {}

    def new_pool():
        return ProcessPoolExecutor(n_workers, mp_context=mp.get_context("spawn"), initializer=_init_worker,
                                   **extra)

    def write(rows):
        pd.DataFrame(rows).reindex(columns=columns).to_csv(out, mode="a", header=not os.path.exists(out),
                                                           index=False)

    pending, running, done = list(tasks), {}, 0
    pool = new_pool()
    try:
        while pending or running:
            while pending and len(running) < n_workers:
                task = pending.pop(0)
                fut = pool.submit(_call, fn, task, log_path(task) if log_path else None)
                running[fut] = (task, time.time())
            finished, _ = wait(list(running), timeout=1.0, return_when=FIRST_COMPLETED)
            if stopping:
                raise KeyboardInterrupt
            broken = []
            for fut in finished:
                task, started = running.pop(fut)
                try:
                    rows = fut.result()
                except BrokenProcessPool:
                    broken.append((task, started))
                    continue
                except Exception as e:                # fn itself raised: record it, the run goes on
                    rows = [{**task_row(task), "error": f"{type(e).__name__}: {e}",
                             "minutes": (time.time() - started) / 60}]
                write(rows)
                done += 1
                err = rows[0].get("error")
                elapsed = (time.time() - t0) / 3600
                left = elapsed / done * (len(tasks) - done)
                peak = rows[0].get("peak_gb")
                print(f"[{done}/{len(tasks)}, {100 * done / len(tasks):.0f}%] {describe(rows[0])}: "
                      f"{err or format(rows[0].get('minutes', 0), '.1f') + ' min'}"
                      f"{'' if peak is None else f', peak {peak:.1f} GB'}; elapsed {elapsed:.1f} h, "
                      f"about {left:.1f} h left", flush=True)
            if broken:
                # a worker ended abruptly: every task in progress is lost; record them and start again
                lost = broken + [running[f] for f in running]
                for task, started in lost:
                    write([{**task_row(task), "minutes": (time.time() - started) / 60,
                            "error": "worker process ended abruptly (most likely out of memory); "
                                     "retried on the next run"}])
                    done += 1
                    print(f"[{done}/{len(tasks)}] {name(task)}: worker ended abruptly after "
                          f"{(time.time() - started) / 60:.0f} min (most likely out of memory)", flush=True)
                running = {}
                _end(pool)
                pool = new_pool()
            if time.time() - last_beat >= 60 * heartbeat_min and running:
                last_beat = time.time()
                rss = _rss_gb(list(getattr(pool, "_processes", {}) or {}))
                print(f"  running: " + "; ".join(f"{name(t)} {(time.time() - s) / 60:.0f} min"
                                                 for t, s in running.values())
                      + (f" | workers' memory {', '.join(f'{g:.1f}' for g in sorted(rss, reverse=True))} GB"
                         if rss else ""), flush=True)
        pool.shutdown(wait=True)
    except KeyboardInterrupt:
        _end(pool)
        print("stopped; finished tasks are kept, and a rerun resumes", flush=True)
    except BaseException:
        _end(pool)                                    # a failure outside a task: stop, then report it
        raise
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
# ---------------------------------------------------------------------------------------------------
# Runs of the pooled pathway from a run file
# ---------------------------------------------------------------------------------------------------

KEYS = {"name", "basins", "basins_file", "model_outputs", "start", "end", "censoring", "usgs_cache", "workers",
        "resample_rule", "selection", "adequacy", "seasonal", "output"}
COLUMNS = ["gage", "setting", "committed_tier", "selected", "review_required", "flags", "minutes", "peak_gb",
           "error", "trace"]
KEY = ["gage", "setting"]


def _config_classes():
    from model_selection.pipeline.config import OutputConfig
    from model_selection.preprocessing.seasonal import SeasonalConfig
    from model_selection.selection.config import AdequacyConfig, SelectionConfig
    return {"selection": SelectionConfig, "adequacy": AdequacyConfig, "seasonal": SeasonalConfig,
            "output": OutputConfig}


def load_run(path: str) -> dict:
    """The run file, checked: required keys present, no unknown keys, each section's keys fields of its
    configuration class."""
    try:
        import yaml
    except ImportError as e:
        raise ImportError("run files need PyYAML: pip install model_selection[batch]") from e
    with open(path) as f:
        spec = yaml.safe_load(f) or {}
    unknown = set(spec) - KEYS
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}; allowed: {sorted(KEYS)}")
    for k in ("name", "model_outputs", "start", "end"):
        if k not in spec:
            raise ValueError(f"{path}: '{k}' is required")
    if ("basins" in spec) == ("basins_file" in spec):
        raise ValueError(f"{path}: give exactly one of 'basins' and 'basins_file'")
    for section, cls in _config_classes().items():
        fields = {f.name for f in dataclasses.fields(cls)} - ({"output_dir"} if section == "output" else set())
        bad = set(spec.get(section) or {}) - fields
        if bad:
            raise ValueError(f"{path}: {section}: unknown fields {sorted(bad)}; allowed: {sorted(fields)}")
    cens = spec.get("censoring", [None])
    spec["censoring"] = [cens] if not isinstance(cens, list) else cens
    for q in spec["censoring"]:
        if q is not None and not 0 < float(q) < 1:
            raise ValueError(f"{path}: censoring entries are null or a quantile in (0, 1); got {q!r}")
    return spec


def basins(spec: dict, root: str) -> list[str]:
    if "basins" in spec:
        return [str(b).strip().zfill(8) for b in spec["basins"]]
    path = os.path.join(root, spec["basins_file"])
    with open(path) as f:
        first = f.readline()
    if "gauge_id" in first or "gage" in first:
        col = "gauge_id" if "gauge_id" in first else "gage"
        return pd.read_csv(path, dtype={col: str})[col].str.strip().str.zfill(8).tolist()
    return [line.strip().zfill(8) for line in open(path) if line.strip()]


def _setting(q) -> str:
    """The name of a censoring setting: uncensored, or censored_<quantile>."""
    return "uncensored" if q is None else f"censored_{float(q):g}"


def run_one(task) -> dict:
    """One basin under one censoring setting: load_basin, then run_pooled_analysis."""
    gage, q, spec, root, out_dir = task
    row = {"gage": gage, "setting": _setting(q)}
    t0 = time.time()
    folder = os.path.join(out_dir, gage)
    os.makedirs(folder, exist_ok=True)
    handler = logging.FileHandler(os.path.join(folder, f"{gage}_{_setting(q)}.log"), mode="w")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().handlers[:] = [handler]
    logging.getLogger().setLevel(logging.INFO)
    try:
        from model_selection.io.basin import load_basin
        from model_selection.pipeline.pooled.pathway import run_pooled_analysis
        from model_selection.preprocessing.censoring import Censoring
        cls = _config_classes()
        cfg = {k: cls[k](**(spec.get(k) or {})) for k in ("selection", "adequacy", "seasonal")}
        output = cls["output"](output_dir=folder, **(spec.get("output") or {}))
        data = load_basin(os.path.join(root, spec["model_outputs"].format(gage=gage)), gage, str(spec["start"]),
                          str(spec["end"]), resample_rule=spec.get("resample_rule", "nearest"),
                          usgs_cache_dir=os.path.join(root, spec.get("usgs_cache", "usgs_cache")))
        res = run_pooled_analysis(data, cfg["selection"], cfg["adequacy"], output, seasonal=cfg["seasonal"],
                                  censoring=None if q is None else Censoring(float(q)))
        from model_selection.pipeline.results import pooled_result_to_dict
        d = pooled_result_to_dict(res)
        row.update(committed_tier=res.committed_tier, selected=";".join(res.selection.selected),
                   review_required=bool(d.get("review_required")),
                   flags=";".join(f["code"] for f in d.get("review_flags", [])))
    except Exception as e:
        row.update(error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-800:])
        logging.getLogger(__name__).exception("run failed")
    row["minutes"] = (time.time() - t0) / 60
    handler.close()
    return row


def run(run_file: str, root: str = ".", workers: int | None = None) -> str:
    """Run every basin of the run file under every censoring setting, resuming; returns the output folder."""
    from model_selection.io.summary import summarize_result_files, write_summary_csv
    spec = load_run(run_file)
    out_dir = os.path.join(root, "selection_output", str(spec["name"]))
    os.makedirs(out_dir, exist_ok=True)
    kept = os.path.join(out_dir, "run.yaml")
    if os.path.exists(kept):
        if load_run(kept) != spec:
            raise SystemExit(f"{run_file} differs from the run file this output was made with ({kept}); "
                             "give the run a new name, or restore the file")
    else:
        shutil.copyfile(run_file, kept)
    gages = basins(spec, root)
    out = os.path.join(out_dir, "runs.csv")
    done = done_keys(out, COLUMNS, KEY)
    tasks = [(g, q, spec, root, out_dir) for g in gages for q in spec["censoring"] if (g, _setting(q)) not in done]
    print(f"{spec['name']}: {len(gages)} basins x {len(spec['censoring'])} censoring settings; "
          f"{len(tasks)} runs to do; output {out_dir}", flush=True)
    run_tasks(tasks, run_one, out, COLUMNS, workers or int(spec.get("workers", os.environ.get("WORKERS", 1))),
              lambda r: f"{r['gage']} {r['setting']}", name=lambda t: f"{t[0]} {_setting(t[1])}",
              task_row=lambda t: {"gage": t[0], "setting": _setting(t[1])})
    write_summary_csv(summarize_result_files(out_dir), os.path.join(out_dir, "summary.csv"))
    print(f"wrote {os.path.join(out_dir, 'summary.csv')}", flush=True)
    return out_dir


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m model_selection.batch", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_file")
    ap.add_argument("--root", default=os.environ.get("ROOT", "."),
                    help="the folder that the run file's paths are relative to, and where output is written")
    ap.add_argument("--workers", type=int, default=None, help="runs in parallel (overrides the run file)")
    a = ap.parse_args(argv)
    run_file = a.run_file if os.path.exists(a.run_file) else os.path.join(a.root, a.run_file)
    run(run_file, a.root, a.workers)


if __name__ == "__main__":
    sys.exit(main())

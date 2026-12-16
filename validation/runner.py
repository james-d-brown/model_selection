"""Resumable task runner shared by the validation runners: tasks run in spawned worker processes; each
finished task's rows are appended at once to the results file under fixed columns; a rerun skips the tasks
already done (by key); creating OUT.stop stops the run, keeping finished tasks; a failed task is recorded
with its error and retried on the next run. Suited to long unattended runs, in a container or not: each
finished task prints one line with the share done, the time elapsed and an estimate of the time left
(from the rate at which tasks have finished so far; rough until each worker has finished a few).
(Copied from scripts/validation/runner.py, with the progress line.)"""
from __future__ import annotations

import multiprocessing as mp
import os
import signal
import time

import pandas as pd


def _init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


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
    return pd.read_csv(out, dtype=dtype or {"basin": str}).reindex(columns=columns)


def done_keys(out: str, columns: list[str], key: list[str]) -> set:
    df = read(out, columns)
    if "error" in df:
        df = df[df.error.isna()]
    return set(map(tuple, df[key].astype(str).values.tolist()))


def run_tasks(tasks: list, fn, out: str, columns: list[str], workers: int, describe=lambda row: "") -> None:
    print(f"{len(tasks)} tasks on {workers} workers; stop: create {out}.stop", flush=True)
    stop = out + ".stop"
    if os.path.exists(stop):
        os.remove(stop)
    if not tasks:
        return
    conform(out, columns)                             # appended rows then match the file's header
    t0 = time.time()
    # one linear-algebra thread per worker process: spawned workers inherit this environment before they
    # import numpy (the package's own threads are set per task, model_selection.parallel)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    pool = mp.get_context("spawn").Pool(max(1, min(workers, len(tasks))), initializer=_init_worker)
    try:
        it = pool.imap_unordered(fn, tasks)
        done = 0
        for i in range(len(tasks)):
            while True:
                if os.path.exists(stop):
                    raise KeyboardInterrupt
                try:
                    rows = it.next(timeout=1.0)
                    break
                except mp.TimeoutError:
                    continue
            rows = rows if isinstance(rows, list) else [rows]
            pd.DataFrame(rows).reindex(columns=columns).to_csv(out, mode="a", header=not os.path.exists(out),
                                                               index=False)
            err = rows[0].get("error")
            done += 1
            elapsed = (time.time() - t0) / 3600
            left = elapsed / done * (len(tasks) - done)
            print(f"[{done}/{len(tasks)}, {100 * done / len(tasks):.0f}%] {describe(rows[0])}: "
                  f"{err or format(rows[0].get('minutes', 0), '.1f') + ' min'}; elapsed {elapsed:.1f} h, "
                  f"about {left:.1f} h left", flush=True)
        pool.close()
    except KeyboardInterrupt:
        pool.terminate()
        print("stopped; finished tasks are kept, and a rerun resumes", flush=True)
    except BaseException:
        pool.terminate()                    # a failure outside a task: stop the workers, then report it
        raise
    finally:
        pool.join()

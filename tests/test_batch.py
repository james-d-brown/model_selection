"""Runs from a run file (model_selection.batch): every basin under every censoring setting, written under
selection_output/<name>/, resumed without rerunning, and refused when the run file is mistyped or changed."""
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from model_selection import batch

GAGE = "01139000"


def _parquet(path, formulation, values, times):
    table = pa.Table.from_pandas(pd.DataFrame({"sim_flow": values.astype(np.float32)},
                                              index=pd.Index(times, name="value_time")))
    meta = {**(table.schema.metadata or {}), b"feature_id": GAGE.encode(), b"formulation": formulation.encode(),
            b"measurement_unit": b"cfs"}
    pq.write_table(table.replace_schema_metadata(meta), path)


@pytest.fixture
def root(tmp_path):
    """Two formulations (one informative) and a USGS record already in the cache, so no request is made."""
    rng = np.random.default_rng(0)
    times = pd.date_range("2001-01-01", "2006-12-31", freq="D", tz="UTC")
    x = np.convolve(rng.gamma(0.5, 2.0, len(times) + 30), np.exp(-np.arange(30) / 5.0), "valid")[:len(times)] + 1
    folder = tmp_path / "model_outputs" / GAGE
    folder.mkdir(parents=True)
    _parquet(folder / "good.parquet", "good", x * np.exp(0.1 * rng.standard_normal(len(times))), times)
    _parquet(folder / "noise.parquet", "noise", rng.permutation(x), times)
    obs = pd.Series(x * np.exp(0.05 * rng.standard_normal(len(times))), index=times, name="value")
    obs.index.name = "time"
    cache = tmp_path / "usgs_cache" / GAGE
    cache.mkdir(parents=True)
    for y in range(2001, 2007):
        obs[obs.index.year == y].to_frame().to_parquet(cache / f"00060_{y}.parquet")
    return tmp_path


def _run_file(root, **extra):
    text = ("name: test_run\n"
            f"basins: ['{GAGE}']\n"
            "model_outputs: model_outputs/{gage}\n"
            "start: '2001-01-01'\nend: '2006-12-31'\n"
            "censoring: [null, 0.9]\n"
            "workers: 1\n"
            "selection: {measure: linear, n_permutations: 99, seed: 1}\n"
            "adequacy: {n_permutations: 99}\n"
            "output: {assumption_plots: false, dependence_plot: false}\n")
    text += "".join(f"{k}: {v}\n" for k, v in extra.items())
    path = root / "run.yaml"
    path.write_text(text)
    return str(path)


def test_each_basin_runs_under_each_censoring_setting_and_resumes(root, capsys):
    out = batch.run(_run_file(root), str(root))
    runs = pd.read_csv(os.path.join(out, "runs.csv"), dtype={"gage": str})
    assert sorted(runs.setting) == ["censored_0.9", "uncensored"]
    assert runs.error.isna().all(), runs.error.tolist()
    assert all(s == "good" for s in runs.selected)
    files = os.listdir(os.path.join(out, GAGE))
    assert f"{GAGE}_pooled_result.json" in files and f"{GAGE}_pooled_censored_result.json" in files
    assert f"{GAGE}_uncensored.log" in files
    assert len(pd.read_csv(os.path.join(out, "summary.csv"))) == 2
    assert os.path.exists(os.path.join(out, "run.yaml"))
    batch.run(_run_file(root), str(root))                 # resumed: nothing left to run
    assert "0 runs to do" in capsys.readouterr().out
    assert len(pd.read_csv(os.path.join(out, "runs.csv"))) == 2


def test_a_changed_run_file_is_refused_for_the_same_output(root):
    batch.run(_run_file(root), str(root))
    with pytest.raises(SystemExit, match="differs"):
        batch.run(_run_file(root, resample_rule="nearest"), str(root))


@pytest.mark.parametrize("extra, match", [({"censor": "[0.9]"}, "unknown keys"),
                                          ({"censoring": "[1.5]"}, "quantile")])
def test_a_mistyped_run_file_is_refused(root, extra, match):
    path = _run_file(root)
    text = open(path).read().replace("censoring: [null, 0.9]\n", "")
    open(path, "w").write(text + "".join(f"{k}: {v}\n" for k, v in extra.items()))
    with pytest.raises(ValueError, match=match):
        batch.load_run(path)


def test_an_unknown_configuration_field_is_refused(root):
    path = _run_file(root)
    open(path, "a").write("seasonal: {harmonic: 3}\n")
    with pytest.raises(ValueError, match="seasonal: unknown fields"):
        batch.load_run(path)


SLOW_TASK = '''
import time

def task(i):
    time.sleep(0.2 if i == 0 else 30)
    return {"i": i, "minutes": 0.0}
'''


@pytest.mark.skipif(os.name == "nt", reason="SIGTERM is a POSIX signal: Windows ends the process at once. "
                                           "The containers run Linux, where this applies.")
def test_a_stop_signal_ends_the_run_and_keeps_finished_tasks(tmp_path):
    """docker stop sends SIGTERM: the runner ends the tasks in progress, keeps the finished ones and says so."""
    import signal
    import subprocess
    import sys
    import time
    (tmp_path / "slow_task.py").write_text(SLOW_TASK)
    out = tmp_path / "runs.csv"
    code = ("from model_selection.batch import run_tasks\nimport slow_task\n"
            f"run_tasks([0, 1, 2], slow_task.task, {str(out)!r}, ['i', 'minutes', 'error'], 3)\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), os.getcwd()])}
    proc = subprocess.Popen([sys.executable, "-c", code], env=env, stdout=subprocess.PIPE, text=True)
    t0 = time.time()
    while not out.exists() and time.time() - t0 < 60:
        time.sleep(0.2)
    proc.send_signal(signal.SIGTERM)
    stdout, _ = proc.communicate(timeout=30)
    assert proc.returncode == 0 and time.time() - t0 < 25
    assert "stopped; finished tasks are kept" in stdout
    assert pd.read_csv(out).i.tolist() == [0]


TASKS = '''
import logging
import os
import time

def task(i):
    logging.getLogger("demo").info(f"working on {i}")
    if i == 1:
        os._exit(1)                     # the worker dies, as when the system kills it for memory
    time.sleep(0.3)
    return {"i": i, "minutes": 0.0}
'''


def test_a_worker_that_dies_is_reported_and_the_run_continues(tmp_path, capsys, monkeypatch):
    """A worker killed mid-task (out of memory, say) does not hang the run: its task is recorded with the
    error, to be retried, and the other tasks finish. Each task logs to its own file; rows carry peak memory."""
    import sys
    (tmp_path / "demo_tasks.py").write_text(TASKS)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), os.getcwd()]))
    import importlib
    demo_tasks = importlib.import_module("demo_tasks")   # written above, at run time
    out = str(tmp_path / "runs.csv")
    batch.run_tasks([0, 1, 2, 3], demo_tasks.task, out, ["i", "minutes", "peak_gb", "error"], 2,
                    describe=lambda r: f"task {r.get('i')}", name=lambda t: f"task {t}",
                    task_row=lambda t: {"i": t}, log_path=lambda t: str(tmp_path / "logs" / f"{t}.log"),
                    heartbeat_min=0.001)
    printed = capsys.readouterr().out
    assert "running: task" in printed and "ended abruptly" in printed
    rows = pd.read_csv(out)
    assert sorted(rows.i) == [0, 1, 2, 3]
    ok = rows[rows.error.isna()]
    assert "ended abruptly" in rows[rows.i == 1].error.iloc[0]
    assert {0, 2, 3} - set(ok.i) <= {0, 2, 3} and len(ok) >= 2  # a task alongside the dead one may be lost too
    assert "working on 0" in (tmp_path / "logs" / "0.log").read_text()
    if sys.platform != "win32":
        assert ok.peak_gb.notna().all()
    assert batch.done_keys(out, ["i", "minutes", "peak_gb", "error"], ["i"]) == {(str(i),) for i in ok.i}

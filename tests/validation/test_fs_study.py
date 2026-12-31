"""The fully synthetic study's runner (validation.fully_synthetic.study): one short realization through the released
pipeline, recorded with the fingerprints of its construction and generator, and skipped when run again."""
import pandas as pd
import pytest

from validation.fully_synthetic import fingerprint as FPR
from validation.fully_synthetic import study as ST


def test_one_realization_runs_and_is_recorded(tmp_path):
    args = ["run", "--out", str(tmp_path), "--basins", "03140000", "--seeds", "1", "--years", "1",
            "--modes", "uncensored", "--starts", "linear", "--workers", "1"]
    ST.main(args)
    runs = pd.read_csv(tmp_path / "runs.csv", dtype={"basin": str, "construction": str, "generator": str})
    assert len(runs) == 1
    r = runs.iloc[0]
    assert r.basin == "03140000" and pd.isna(r.error)
    assert r.construction == FPR.construction_id("03140000") and r.generator == FPR.generator_code_id()
    ST.main(args)                                                  # a finished row is skipped
    assert len(pd.read_csv(tmp_path / "runs.csv")) == 1


def _quiet_study(monkeypatch):
    """small_scale_study.main copies its output to the console's original handle and a log file, and leaves
    sys.stdout replaced: under pytest (on Windows the original handle is invalid there) write to the log only, and
    restore sys.stdout after the test."""
    import sys
    from validation import small_scale_study as SSS
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(SSS, "_Tee", lambda *streams: streams[-1])
    return SSS


def test_small_scale_study_fs_step_runs_then_answers_then_scores(tmp_path, monkeypatch):
    SSS = _quiet_study(monkeypatch)
    calls = []
    monkeypatch.setattr(ST, "main", lambda argv: calls.append(argv))
    SSS.main(["fs", "--root", str(tmp_path), "--basins", "03140000,11124500", "--first-seed", "3", "--seeds", "2",
              "--years", "5", "--modes", "censored", "--fs-starts", "linear", "cmi", "--workers", "3"])
    assert [c[0] for c in calls] == ["run", "answers", "score"]
    out = str(tmp_path / "selection_output" / "small_scale_study" / "c11_fully_synthetic")
    run = calls[0]
    assert run[run.index("--out") + 1] == out and run[run.index("--workers") + 1] == "3"
    assert run[run.index("--basins") + 1:run.index("--seeds")] == ["03140000", "11124500"]
    assert run[run.index("--seeds") + 1:run.index("--years")] == ["3", "4"]
    assert run[run.index("--years") + 1] == "5"
    assert run[run.index("--starts") + 1:run.index("--threads")] == ["linear", "cmi"]
    assert all(c[c.index("--out") + 1] == out for c in calls)


def test_small_scale_study_fs_step_needs_a_record_length(tmp_path, monkeypatch):
    SSS = _quiet_study(monkeypatch)
    with pytest.raises(SystemExit):
        SSS.main(["fs", "--root", str(tmp_path), "--years", "0"])

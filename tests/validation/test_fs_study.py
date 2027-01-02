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
    names = [c[0] for c in calls]
    assert names[0] == "run" and names[-2:] == ["answers", "score"]
    rounds = [c for c in calls if c[0] == "round"]       # R2's fixed round: 2 basins x (linear + cmi), censored only
    assert len(rounds) == 4 and all(c[c.index("--given") + 1].count(",") == 4 for c in rounds)
    assert {(c[c.index("--tier") + 1], c[c.index("--version") + 1]) for c in rounds} == {("linear", "method"),
                                                                                           ("cmi", "method")}
    out = str(tmp_path / "selection_output" / "small_scale_study" / "c11_fully_synthetic")
    run = calls[0]
    assert run[run.index("--out") + 1] == out and run[run.index("--workers") + 1] == "3"
    assert run[run.index("--basins") + 1:run.index("--seeds")] == ["03140000", "11124500"]
    assert run[run.index("--seeds") + 1:run.index("--years")] == ["3", "4"]
    assert run[run.index("--years") + 1] == "5"
    assert run[run.index("--starts") + 1:run.index("--threads")] == ["linear", "cmi"]
    assert all(c[c.index("--out") + 1] == out for c in calls)
    assert all(c[c.index("--years") + 1] == "5" for c in rounds)


def test_small_scale_study_fs_step_needs_a_record_length(tmp_path, monkeypatch):
    SSS = _quiet_study(monkeypatch)
    with pytest.raises(SystemExit):
        SSS.main(["fs", "--root", str(tmp_path), "--years", "0"])


def test_a_targeted_round_tests_the_remaining_candidates_after_the_fixed_set():
    from validation.fully_synthetic import study as S
    row = S.round_one(("01139000", 1, 1, "uncensored", "linear", ["mHm_basin"], 1, "method"))
    assert row["error"] == "", row["error"]
    assert row["winner"] and row["winner"] != "mHm_basin"
    assert row["candidates"].split(";") and "mHm_basin" not in row["candidates"].split(";")
    assert row["accepted"] in (True, False) and 0.0 <= row["p_value"] <= 1.0
    assert row["construction"] == FPR.construction_id("01139000") and row["generator"] == FPR.generator_code_id()


def test_only_formulations_exactly_null_given_the_set_are_scored_as_nulls():
    from validation.fully_synthetic import nulls as NL
    from validation.fully_synthetic.construction import Construction
    con = Construction("01139000")
    assert NL.exact_nulls(con, ["VIC_basin"]) == ["NU"]
    assert NL.exact_nulls(con, ["mHm_basin", "q_sim_fuse_900"]) == ["NU", "R1"]
    assert NL.exact_nulls(con, con.names[1:]) == ["NU", "R1", "R2"]


def test_the_search_nulls_leave_the_realization_unchanged_and_nu_is_an_independent_copy_of_its_member():
    import numpy as np
    from validation.fully_synthetic import nulls as NL
    from validation.fully_synthetic.construction import Construction, realization
    con = Construction("03140000")
    dates, Qcon = realization(con, 3, 5)
    names, Q = NL.search_from(con, dates, Qcon, 5, with_r2=True)
    assert names == list(con.names) + ["R1", "NU", "R2"]
    for n in con.names + ["R1"]:                       # the members and R1 are the construction's own draws
        assert np.array_equal(Q[:, names.index(n)], Qcon[:, con.series.index(n)])
    nu, member = Q[:, names.index("NU")], Q[:, names.index(con.nulls["r1_member"])]
    assert not np.array_equal(nu, member) and (nu > 0).all()
    # NU is the member's series in the realization of another seed stream: the same code path, another draw
    _, Qother = realization(con, 3, 6)
    assert not np.array_equal(nu, Qother[:, con.series.index(con.nulls["r1_member"])])
    r2 = Q[:, names.index("R2")]                        # the members' mean times noise of mean one
    level = np.mean([Qcon[:, con.series.index(m)] for m in con.names[1:]], axis=0)
    assert abs(np.mean(r2 / level) - 1) < 0.1


def test_rf_is_the_selection_mean_times_noise_and_an_empty_selection_has_no_rf_round():
    import numpy as np
    from validation.fully_synthetic import nulls as NL
    from validation.fully_synthetic import study as S
    from validation.fully_synthetic.construction import Construction
    con = Construction("03140000")
    dates, names, Q = NL.search_realization(con, 2, 7)
    sel = Q[:, [names.index("HBV_ub"), names.index("mHm_basin")]]
    rf = NL.rf_flow(con, dates, sel, 7)
    assert rf.shape == (len(dates),) and abs(np.mean(rf / sel.mean(axis=1)) - 1) < 0.15
    out = S.rf_round(con, dates, None, [], "linear", "uncensored", 7, "linear", 1)
    assert out["rf_note"].startswith("empty final selection")


def test_the_oracle_knows_r2_and_rf_given_their_parents_exactly():
    import numpy as np
    from validation.fully_synthetic import nulls as NL
    from validation.fully_synthetic.construction import Construction, realization
    from validation.fully_synthetic.oracle_means import FSOracle
    con = Construction("03140000")
    dates, Qcon = realization(con, 3, 2)
    names, Q = NL.search_from(con, dates, Qcon, 2, with_r2=True)
    mf = np.column_stack([Q[:, names.index(m)] for m in con.names[1:]])
    o = FSOracle(con, dates, Qcon, extra={"NU": Q[:, names.index("NU")]},
                 means={"R2": (Q[:, names.index("R2")], list(con.names[1:]), mf)})
    rows = np.arange(0, len(dates), 97)
    y, w = o._mean_null("R2", list(con.names[1:]), rows, None)
    assert np.allclose(w.sum(axis=1), 1.0)
    assert np.allclose((w * y ** 2).sum(axis=1), mf[rows].mean(axis=1), rtol=1e-3)   # noise of mean one
    with pytest.raises(ValueError):
        o._mean_null("R2", list(con.names[1:3]), rows, None)                          # only given all parents


def test_the_free_form_version_has_nu_and_rf_as_its_other_nulls():
    import numpy as np
    from validation.fully_synthetic import freeform_exact as FF
    from validation.fully_synthetic import nulls as NL
    from validation.fully_synthetic.construction import Construction
    con = Construction("03140000")
    dates, Qcon, levels = FF.realization(con, 2, 3)
    names, Q = NL.ff_search_from(con, dates, Qcon, 3)
    nu = Q[:, names.index("NU")]
    ok = np.isfinite(nu)
    assert set(np.unique(nu[ok])) <= set(np.unique(Q[ok, names.index(con.nulls["r1_member"])]))   # its two values
    assert (np.isfinite(Q).all(axis=1) == ok).all()
    rf = NL.ff_rf_flow(Q[:, [names.index("HBV_ub")]], 3)
    v = FF.violations(con, dates, np.column_stack([Q[:, 0], Q[:, names.index("HBV_ub")], rf]), levels, ["HBV_ub"],
                      ["RF"], 1, names=["QObs", "HBV_ub", "RF"], parents=["HBV_ub"])
    assert v["RF"] == 0.0


def _round_rows(given, rows, version="method", fingerprints=True):
    base = dict(basin="01139000", years=20, mode="uncensored", tier="linear", given=given, p_value=0.5, effect=0.0,
                n_samples=10, inaccuracy="", violation="", candidates="", error="", minutes=1, peak_gb=1)
    out = []
    for seed, (winner, accepted) in enumerate(rows, start=1):
        r = dict(base, seed=seed, winner=winner, accepted=accepted, version=version,
                 construction=FPR.construction_id("01139000") if fingerprints else "",
                 generator=FPR.generator_code_id() if fingerprints else "")
        out.append(r)
    return pd.DataFrame(out)


def test_score_summarizes_every_round_file_without_runs_or_answers(tmp_path):
    from validation.fully_synthetic.construction import Construction
    members = ";".join(Construction("01139000").names[1:])
    (tmp_path / "rounds").mkdir()
    cur = _round_rows(members, [("R2", True), ("NU", False), ("R1", True), ("R2", False)])
    stale = _round_rows(members, [("NU", True)]).assign(seed=9, generator="earlier")
    unverified = _round_rows(members, [("NU", False)], fingerprints=False).assign(seed=10)
    pd.concat([cur, stale, unverified]).to_csv(tmp_path / "rounds" / "a.csv", index=False)
    # a file from before the current harness (no version column) is left out
    _round_rows("mHm_basin", [("NU", True)]).drop(columns=["version", "construction", "generator"]) \
        .to_csv(tmp_path / "rounds" / "old.csv", index=False)
    # one set that is not the members: there only NU is null, and R2 is a candidate
    _round_rows("VIC_basin", [("R2", True), ("NU", False)]).to_csv(tmp_path / "rounds" / "b.csv", index=False)
    ST.main(["score", "--out", str(tmp_path)])
    s = pd.read_csv(tmp_path / "round_summary.csv", dtype={"basin": str}, keep_default_na=False).set_index("given")
    assert set(s.index) == {members, "VIC_basin"}
    m = s.loc[members]
    assert (m.rounds, m.null_accepted, m.nulls, m.unverified) == (5, 2, "NU;R1;R2", 1)
    assert m.rate == pytest.approx(0.4) and m.rate < m.upper_97_5 < 1
    v = s.loc["VIC_basin"]
    assert (v.rounds, v.null_accepted, v.nulls, v.candidates_accepted) == (2, 0, "NU", "R2:1")

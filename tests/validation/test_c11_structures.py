"""C11's semi-synthetic structures (validation.c11.structures) on a stand-in basin: exact specialists, the
shared-errors factor, the near-copy's error from the measurement error, and the guard against old sizes.
The stand-in's rerun scales each component by a fixed factor, so no model is run."""
import numpy as np
import pandas as pd
import pytest

from validation.c11 import structures as S

RERUN = (1.15, 1.05, 1.10)          # the stand-in rerun's error in fast, inter and base


class Basin:
    def __init__(self, years=8, seed=0):
        rng = np.random.default_rng(seed)
        self.gauge = "TEST"
        self.dates = pd.date_range("2000-10-01", periods=365 * years + years // 4, freq="D")
        n = len(self.dates)
        d = np.arange(n)
        season = 1.0 + 0.5 * np.sin(2 * np.pi * d / 365.25)
        base = season * np.exp(np.convolve(rng.standard_normal(n), np.ones(30) / 30, "same"))
        inter = np.clip(season * rng.gamma(0.6, 1.0, n) - 0.5, 0, None)
        fast = np.clip(rng.gamma(0.3, 2.0, n) - 0.4, 0, None)
        self.truth = pd.DataFrame({"fast": fast, "inter": inter, "base": base, "flow": fast + inter + base},
                                  index=self.dates)
        self.observed = np.ones(n, bool)
        self.forcing = pd.DataFrame({"prcp": rng.gamma(0.5, 4.0, n)}, index=self.dates)
        wet = self.forcing.prcp.to_numpy() >= 1.0
        start = wet & ~np.r_[False, wet[:-1]]
        self.storm = np.where(wet, np.cumsum(start) - 1, -1)
        self.n_storms = int(start.sum())
        self.efold = {"base": 30.0, "inter": 3.0, "flow": 10.0}

    def rerun(self, params=None, forcing=None):
        t = self.truth
        return t.fast.to_numpy() * RERUN[0], t.inter.to_numpy() * RERUN[1], t.base.to_numpy() * RERUN[2]


@pytest.fixture(scope="module")
def basin():
    return Basin()


@pytest.fixture(autouse=True)
def shared(monkeypatch):
    monkeypatch.setattr(S, "measured_errors", lambda gauge: {"shared_sd": 0.05})
    # N0 runs the model on outside weather; the stand-in returns the true flow reversed in time
    monkeypatch.setattr(S.T, "n0_series", lambda b, rng, record, pool=None: b.truth.flow.to_numpy()[::-1].copy())


def test_specialists_carry_their_true_component_exactly_and_the_rerun_elsewhere(basin):
    spec, comp, deg = S.specialists(basin, np.random.default_rng(1))
    t = basin.truth
    others = {"fast": t.inter * RERUN[1] + t.base * RERUN[2], "inter": t.fast * RERUN[0] + t.base * RERUN[2],
              "base": t.fast * RERUN[0] + t.inter * RERUN[1]}
    for c in ("fast", "inter", "base"):
        assert np.array_equal(comp[c], t[c].to_numpy())
        assert np.allclose(deg[c], others[c].to_numpy())
        assert np.allclose(spec[c], t[c].to_numpy() + others[c].to_numpy())


def test_the_shared_factor_is_common_and_has_its_size_on_the_square_root_scale(basin):
    sd = 0.05
    _, comp, _ = S.specialists(basin, np.random.default_rng(2), shared_sd=sd)
    t = basin.truth
    on = (t.fast > 0).to_numpy() & (t.inter > 0).to_numpy()
    f = comp["fast"][on] / t.fast.to_numpy()[on]
    assert np.allclose(f, comp["inter"][on] / t.inter.to_numpy()[on])     # one factor for every specialist
    assert abs(np.mean(comp["base"] / t.base.to_numpy()) - 1) < 0.02
    assert abs(np.std(0.5 * np.log(comp["base"] / t.base.to_numpy())) - sd) < 0.2 * sd


def test_sizes_take_the_near_copy_from_the_measurement_error(basin):
    sizes, _ = S.choose_sizes(basin)
    assert sizes["version"] == S.SIZES_VERSION and sizes["shared_sd"] == 0.05
    assert 0.0 < sizes["obs_log_sd"] < 0.5
    assert sizes["near_copy_sd"] == pytest.approx([f * sizes["obs_log_sd"] for f in S.NEAR_COPY_FRACTIONS])
    assert S.NEAR_COPY_FRACTIONS == (0.1, 1.0)
    assert S.choose_sizes(basin)[0] == sizes                          # deterministic


def test_the_near_copy_differs_from_its_original_by_its_stated_error(basin):
    sizes, _ = S.choose_sizes(basin)
    for step in (0, 1):
        data, ans = S.structure(basin, 3, "near_copies", step=step, sizes=sizes)
        f = data.formulations
        ratio = (f["S_i_copy"] / f["S_i"]).to_numpy()
        assert ans["copy_sd"] == sizes["near_copy_sd"][step]
        assert abs(np.std(np.log(ratio)) - ans["copy_sd"]) < 0.25 * ans["copy_sd"]
        assert ans["sources"] == {"S_i_copy": "S_i"}


def test_fractional_members_are_each_from_their_own_rerun(basin, monkeypatch):
    calls = []

    def rerun(b, rng):                       # each call a distinct rerun, scaled by its own factor
        k = 1.0 + 0.01 * (len(calls) + 1)
        calls.append(k)
        t = b.truth
        return t.fast.to_numpy() * k, t.inter.to_numpy() * k, t.base.to_numpy() * k

    monkeypatch.setattr(S, "_rerun_storm", rerun)
    sizes, _ = S.choose_sizes(basin)
    data, ans = S.structure(basin, 4, "fractional", years=4, sizes=sizes)
    assert len(calls) == 3                   # three independent reruns, one per member
    idx = data.formulations["C_b"].index
    for i, (name, c) in enumerate((("C_s", "fast"), ("C_i", "inter"), ("C_b", "base"))):
        want = basin.truth[c].reindex(idx).to_numpy() * calls[i]
        assert np.allclose(data.formulations[name].to_numpy(), want)
    assert ans["members"] == ["C_s", "C_i", "C_b"]
    assert ans["nulls"] == ["R1", "R2", "N0"] and "N0" in data.formulations


def test_shared_errors_carries_the_outside_weather_run_and_the_others_do_not(basin):
    sizes, _ = S.choose_sizes(basin)
    assert "N0" in S.structure(basin, 5, "shared_errors", years=4, sizes=sizes)[1]["nulls"]
    for name in ("one_informative", "composites"):
        assert "N0" not in S.structure(basin, 5, name, sizes=sizes)[1]["nulls"]


def test_the_full_record_has_no_outside_weather_run_and_no_all_null_structure(basin):
    sizes, _ = S.choose_sizes(basin)
    for years in (None, 0):
        for name in ("fractional", "shared_errors"):
            data, ans = S.structure(basin, 5, name, years=years, sizes=sizes)
            assert "N0" not in ans["nulls"] and "N0" not in data.formulations and ans["nulls"] == ["R1", "R2"]
        with pytest.raises(ValueError, match="all-null"):
            S.structure(basin, 5, "all_null", years=years, sizes=sizes)
    data, _ = S.structure(basin, 5, "shared_errors", years=None, sizes=sizes)
    assert len(data.obs) == len(basin.dates)                   # the whole record of complete water years
    data, _ = S.structure(basin, 5, "shared_errors", years=4, sizes=sizes)
    assert len(data.obs) in (365 * 4, 365 * 4 + 1)


def test_sizes_from_earlier_rules_are_refused(basin):
    old = {"sd": {"fast": 0.3, "inter": 0.2, "base": 0.2}, "shared_sd": 0.05, "drop": [],
           "near_copy_sd": [0.01, 0.02, 0.05, 0.1, 0.2]}
    with pytest.raises(ValueError, match="version"):
        S.structure(basin, 1, "one_informative", sizes=old)


def test_a_selected_outside_weather_run_is_a_false_selection():
    from validation.c11.semi_synthetic import score
    ans = {"members": ["C_s", "C_i", "C_b"], "equivalent": [], "nulls": ["R1", "R2", "N0"]}
    r = score(ans, {"C_s", "C_i", "C_b", "N0"}, "linear", "uncensored")
    assert r["false_selections"] == "N0" and not r["correct_set"]
    r = score(ans, {"C_s", "C_i", "N0"}, "linear", "uncensored")
    assert r["false_selections"] == "N0" and r["substitutes"] == "" and r["missed"] == "C_b"


@pytest.mark.parametrize("name", ["one_informative", "fractional", "composites", "shared_errors"])
def test_asking_for_the_parts_changes_nothing(basin, name):
    sizes, _ = S.choose_sizes(basin)
    a, _ = S.structure(basin, 7, name, sizes=sizes)
    parts = {}
    b, _ = S.structure(basin, 7, name, sizes=sizes, parts=parts)
    assert parts and set(a.formulations) == set(b.formulations)
    for k in a.formulations:
        assert np.array_equal(a.formulations[k].to_numpy(), b.formulations[k].to_numpy())
    assert np.array_equal(a.obs.to_numpy(), b.obs.to_numpy())


def _step(f, accepted, effect, p=0.01, n_eff=100.0, tier="linear", n_blocks=20.0):
    return {"formulation": f, "accepted": accepted, "effect": effect, "p_value": p, "level": 0.025, "tier": tier,
            "effective_sample_size": n_eff, "n_candidates_tested": 5, "dependence": {"n_blocks": n_blocks}}


def test_the_diagnostic_reads_accepted_members_and_the_stopping_winner_from_the_trajectory():
    from validation.c11.difficulty import read_steps
    result = {"pooled_trajectory": [_step("S_b", True, 0.9), _step("R2", True, 0.2), _step("S_s", True, 0.1),
                                    _step("S_i", False, 0.04, p=0.11, n_eff=87.0)]}
    known, selected = read_steps(result, ["S_s", "S_i", "S_b"])
    assert selected == ["S_b", "R2", "S_s"]
    assert known["S_s"][0] == "accepted" and known["S_s"][1]["given"] == "S_b;R2"
    assert known["S_i"][0] == "stopping winner" and known["S_i"][1]["effective_sample_size"] == 87.0
    assert known["S_i"][1]["given"] == "S_b;R2;S_s" and known["S_i"][1]["n_blocks"] == 20.0


def test_a_member_that_never_won_gets_one_more_round_after_the_runs_selection(monkeypatch):
    from validation.c11 import difficulty as D
    result = {"committed_tier": "linear", "adequacy_floor": 0.02,
              "pooled_trajectory": [_step("S_b", True, 0.9), _step("R1", False, 0.04)]}
    calls = []
    monkeypatch.setattr(D, "prepared", lambda data, mode, seed, threads=1: ("sample", "tiers", "cfg"))
    monkeypatch.setattr(D, "extra_round", lambda sample, tiers, cfg, tier, selected, m, rng:
                        calls.append((tier, list(selected), m)) or {"effect": 0.01, "given": ";".join(selected)})
    ans = {"members": ["S_s", "S_i", "S_b"]}
    rows = {r["member"]: r for r in D.member_rows(result, ans, {"S_b"}, {"S_s", "S_i"}, None, "censored", 3)}
    assert calls == [("linear", ["S_b"], "S_s"), ("linear", ["S_b"], "S_i")]
    assert rows["S_b"]["source"] == "accepted" and rows["S_b"]["outcome"] == "selected"
    assert rows["S_s"]["source"] == "extra round" and rows["S_s"]["outcome"] == "missed"
    assert rows["S_i"]["floor"] == 0.02


def test_an_extra_round_that_fails_is_recorded_and_the_others_go_on(monkeypatch):
    from validation.c11 import difficulty as D
    result = {"committed_tier": "nonlinear", "pooled_trajectory": [_step("C_i", True, 0.8)]}
    monkeypatch.setattr(D, "prepared", lambda *a, **k: (None, None, None))

    def extra(sample, tiers, cfg, tier, selected, m, rng):
        if m == "C_s":
            raise RuntimeError("boom")
        return {"effect": 0.3}
    monkeypatch.setattr(D, "extra_round", extra)
    rows = {r["member"]: r for r in D.member_rows(result, {"members": ["C_s", "C_i", "C_b"]}, {"C_i"},
                                                  {"C_s", "C_b"}, None, "uncensored", 1)}
    assert "boom" in rows["C_s"]["error"] and rows["C_b"]["effect"] == 0.3


def test_kept_series_reproduce_the_realization_exactly(tmp_path):
    from model_selection.io.basin import BasinData
    from validation.c11.difficulty import load_series, save_series
    rng = np.random.default_rng(4)
    idx = pd.date_range("2000-10-01", periods=400, freq="D")
    data = BasinData(gage="X_shared_errors_r1", obs=pd.Series(rng.gamma(1.0, 1.0, 400), index=idx),
                     formulations={k: pd.Series(rng.gamma(1.0, 1.0, 400), index=idx) for k in ("S_s", "R1")})
    save_series(data, tmp_path / "s.series.npz")
    back = load_series(tmp_path / "s.series.npz")
    assert back.gage == data.gage and list(back.formulations) == ["S_s", "R1"]
    assert back.obs.index.equals(idx) and np.array_equal(back.obs.to_numpy(), data.obs.to_numpy())
    assert all(np.array_equal(back.formulations[k].to_numpy(), data.formulations[k].to_numpy()) for k in ("S_s", "R1"))


def test_the_later_step_uses_the_kept_series_and_needs_no_model(tmp_path, monkeypatch):
    import gzip
    import json
    from model_selection.io.basin import BasinData
    from validation.c11 import difficulty as D
    result = {"committed_tier": "linear", "adequacy_floor": 0.02,
              "pooled_trajectory": [_step("S_b", True, 0.9), _step("R1", False, 0.04)]}
    assert D.needs_extra_round(result, ["S_s", "S_b"]) and not D.needs_extra_round(result, ["S_b"])
    base = tmp_path / "results" / "B"
    base.mkdir(parents=True)
    path = str(base / "s1_y20_censored_shared_errors_0.json.gz")
    with gzip.open(path, "wt") as fh:
        json.dump({"answer": {"members": ["S_s", "S_b"]}, "result": result}, fh)
    idx = pd.date_range("2000-10-01", periods=10, freq="D")
    D.save_series(BasinData(gage="B", obs=pd.Series(np.arange(10.0), index=idx),
                            formulations={"S_s": pd.Series(np.ones(10), index=idx)}), D.series_path(path))
    seen = []
    monkeypatch.setattr(D, "prepared", lambda data, mode, seed, threads=1: seen.append(data) or (0, 0, 0))
    monkeypatch.setattr(D, "extra_round", lambda *a: {"effect": 0.01})
    row = {"basin": "B", "seed": 1, "years": 20, "mode": "censored", "structure": "shared_errors", "step": 0,
           "selected": "S_b", "missed": "S_s"}
    opts = {"keep": str(tmp_path / "results"), "sizes": {"B": "{}"}}
    out = D.task(("B", [row], opts))                     # by default: no extra round, no model, no test
    assert not seen and {r["member"]: r["source"] for r in out} == {"S_s": "not computed", "S_b": "accepted"}
    out = D.task(("B", [row], {**opts, "extra_rounds": True}))
    assert len(seen) == 1 and np.array_equal(seen[0].obs.to_numpy(), np.arange(10.0))
    assert {r["member"]: r["source"] for r in out} == {"S_s": "extra round", "S_b": "accepted"}


def test_each_member_gets_what_its_deciding_round_found():
    from validation.c11.difficulty import reason
    base = {"level": 0.025, "floor": 0.02}
    assert reason({**base, "source": "accepted", "p_value": 0.001, "effect": 0.5}) == "accepted"
    assert reason({**base, "source": "stopping winner", "p_value": 0.01, "effect": 0.004}) == \
        "significant, below the floor"
    assert reason({**base, "source": "stopping winner", "p_value": 0.11, "effect": 0.046}) == "not significant"
    assert reason({**base, "source": "extra round", "p_value": 0.01, "effect": 0.05}) == \
        "significant, at or above the floor"
    assert reason({**base, "source": "not computed"}) == "not computed"


def test_the_summary_counts_selections_equivalent_sets_and_misses_by_reason():
    from validation.c11.difficulty import COLUMNS, summary
    row = dict(basin="7060710", seed=1, years=20, mode="censored", structure="composites", step=0, level=0.025,
               floor=0.02, error=None)
    t = pd.DataFrame([{**row, "member": "S_s", "outcome": "selected", "source": "accepted", "p_value": 0.001,
                       "effect": 0.3},
                      {**row, "member": "S_i", "outcome": "substituted", "source": "not computed"},
                      {**row, "member": "S_b", "outcome": "missed", "source": "stopping winner", "p_value": 0.01,
                       "effect": 0.01},
                      {**row, "seed": 2, "member": "S_b", "outcome": "missed", "source": "not computed"}],
                     columns=COLUMNS)
    s = summary(t).iloc[0]
    assert s.basin == "07060710" and s.runs == 2 and s.selected == 1 and s.correct_by_equivalent_set == 1
    assert s.missed == 2 and s.missed_significant_below_the_floor == 1 and s.missed_not_computed == 1
    assert s.missed_not_significant == 0


def test_materiality_follows_the_stopping_rounds_ranking():
    from validation.c11.difficulty import materiality
    stop_ns_small = {"p_value": 0.3, "level": 0.025, "effect": 0.01}       # no candidate significant, max effect small
    stop_ns_large = {"p_value": 0.3, "level": 0.025, "effect": 0.05}
    stop_sig_small = {"p_value": 0.01, "level": 0.025, "effect": 0.01}     # significant, below the floor
    assert materiality("accepted", {"effect": 0.3}, None, 0.02) == "yes"
    assert materiality("stopping winner", {"effect": 0.046}, None, 0.02) == "yes"
    assert materiality("stopping winner", {"effect": 0.004}, None, 0.02) == "no"
    assert materiality("not computed", {}, stop_ns_small, 0.02) == "no"
    assert materiality("not computed", {}, stop_ns_large, 0.02) == "unknown"
    assert materiality("not computed", {}, stop_sig_small, 0.02) == "unknown"


def test_a_recorded_stopping_round_gives_every_members_values():
    from validation.c11.difficulty import member_rows
    stop = {**_step("R1", False, 0.04, p=0.2), "level": 0.025,
            "round_candidates": [{"formulation": "R1", "effect": 0.04, "p_value": 0.2, "effective_sample_size": 90.0},
                                 {"formulation": "S_s", "effect": 0.03, "p_value": 0.3, "effective_sample_size": 120.0}]}
    result = {"committed_tier": "linear", "adequacy_floor": 0.02, "pooled_trajectory": [_step("S_b", True, 0.9), stop]}
    rows = {r["member"]: r for r in member_rows(result, {"members": ["S_s", "S_b"]}, {"S_b"}, {"S_s"}, None,
                                                "uncensored", 1, extra=False)}
    assert rows["S_s"]["source"] == "stopping round" and rows["S_s"]["effective_sample_size"] == 120.0
    assert rows["S_s"]["material"] == "yes" and rows["S_s"]["given"] == "S_b"


def test_the_summary_brackets_the_share_recovered():
    from validation.c11.difficulty import COLUMNS, summary
    row = dict(basin="1139000", seed=1, years=20, mode="censored", structure="shared_errors", step=0, level=0.025,
               floor=0.02, error=None)
    t = pd.DataFrame([{**row, "member": "S_i", "outcome": "selected", "source": "accepted", "material": "yes",
                       "p_value": 0.001, "effect": 0.3},
                      {**row, "member": "S_s", "outcome": "missed", "source": "stopping winner", "material": "no",
                       "p_value": 0.01, "effect": 0.005},
                      {**row, "member": "S_b", "outcome": "missed", "source": "not computed", "material": "unknown"},
                      {**row, "seed": 2, "member": "S_b", "outcome": "missed", "source": "stopping winner",
                       "material": "yes", "p_value": 0.2, "effect": 0.05}], columns=COLUMNS)
    s = summary(t).iloc[0]
    assert s.members == 4 and abs(s.recovered_lower - 0.25) < 1e-12 and abs(s.recovered_upper - 1 / 3) < 1e-12
    assert s.missed_immaterial == 1 and s.missed_material_unknown == 1 and s.missed_more_data_could_address == 1


def test_extra_rounds_are_kept_in_the_runs_file_and_read_back_later(tmp_path, monkeypatch):
    import gzip
    import json
    from model_selection.io.basin import BasinData
    from validation.c11 import difficulty as D
    result = {"committed_tier": "linear", "adequacy_floor": 0.02,
              "pooled_trajectory": [_step("S_b", True, 0.9), _step("R1", False, 0.04)]}
    base = tmp_path / "results" / "B"
    base.mkdir(parents=True)
    path = str(base / "s1_y20_censored_shared_errors_0.json.gz")
    with gzip.open(path, "wt") as fh:
        json.dump({"answer": {"members": ["S_s", "S_b"]}, "result": result}, fh)
    idx = pd.date_range("2000-10-01", periods=10, freq="D")
    D.save_series(BasinData(gage="B", obs=pd.Series(np.arange(10.0), index=idx),
                            formulations={"S_s": pd.Series(np.ones(10), index=idx)}), D.series_path(path))
    calls = []
    monkeypatch.setattr(D, "prepared", lambda data, mode, seed, threads=1: (0, 0, 0))
    monkeypatch.setattr(D, "extra_round", lambda *a: calls.append(1) or
                        {"effect": 0.05, "p_value": 0.2, "level": 0.025})
    row = {"basin": "B", "seed": 1, "years": 20, "mode": "censored", "structure": "shared_errors", "step": 0,
           "selected": "S_b", "missed": "S_s"}
    opts = {"keep": str(tmp_path / "results"), "sizes": {"B": "{}"}}
    D.task(("B", [row], {**opts, "extra_rounds": True}))
    with gzip.open(path, "rt") as fh:
        kept = json.load(fh)
    assert kept["result"] == result and {x["member"]: x["source"] for x in kept["difficulty"]} == \
        {"S_s": "extra round", "S_b": "accepted"}
    assert not list(base.glob("*.tmp"))
    out = D.task(("B", [row], opts))                    # the default step reads them, with no round run
    assert len(calls) == 1 and {r["member"]: r["material"] for r in out} == {"S_s": "yes", "S_b": "yes"}

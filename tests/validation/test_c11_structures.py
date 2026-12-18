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
    data, ans = S.structure(basin, 4, "fractional", sizes=sizes)
    assert len(calls) == 3                   # three independent reruns, one per member
    idx = data.formulations["C_b"].index
    for i, (name, c) in enumerate((("C_s", "fast"), ("C_i", "inter"), ("C_b", "base"))):
        want = basin.truth[c].reindex(idx).to_numpy() * calls[i]
        assert np.allclose(data.formulations[name].to_numpy(), want)
    assert ans["members"] == ["C_s", "C_i", "C_b"]
    assert ans["nulls"] == ["R1", "R2", "N0"] and "N0" in data.formulations


def test_shared_errors_carries_the_outside_weather_run_and_the_others_do_not(basin):
    sizes, _ = S.choose_sizes(basin)
    assert "N0" in S.structure(basin, 5, "shared_errors", sizes=sizes)[1]["nulls"]
    for name in ("one_informative", "composites"):
        assert "N0" not in S.structure(basin, 5, name, sizes=sizes)[1]["nulls"]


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

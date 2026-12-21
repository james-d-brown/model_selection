"""C11's FS structures (validation.synthetic.fs_structures) against Appendix G, G.5.3 Structures for the search:
each provenance claim checked on short records of two basins, one perennial (01139000) and one with zero flow
(11124500). Exact claims are checked exactly; claims about distributions (independence, mean-one noise, the
correlation a size is set to give) within sampling error."""
import numpy as np
import pandas as pd
import pytest

from validation.synthetic import fs_structures as F
from validation.synthetic import generator as G

DATES = pd.date_range("1990-10-01", "2010-09-30", freq="D")
SIZES = {"fractional_rho": {"fast": 0.7, "inter": 0.8, "base": 0.9}, "shared_rho": {"fast": 0.9, "inter": 0.9,
                                                                                    "base": 0.9},
         "near_copy_sd": [0.02, 0.2]}


@pytest.fixture(scope="module")
def types():
    return G.load_types()


def anomaly(x, m):
    return F.to_analysis(np.asarray(x, float)) - m


@pytest.mark.parametrize("gauge", ["01139000", "11124500"])
def test_a_specialist_is_its_exact_component_plus_independent_others_floored_at_the_loss(types, gauge):
    data, ans = F.fs_structure(types[gauge], DATES, 3, "composites", sizes=SIZES)
    m, s, loss = ans["_season"]
    for name, p in ans["_parts"].items():
        c = {"S_s": "fast", "S_i": "inter", "S_b": "base"}[name]
        assert np.array_equal(p["own"], ans["_components"][c])                 # its own component, exactly
        latent = m + p["own"] + sum(p["others"].values()) - loss
        a = F.to_analysis(data.formulations[name].to_numpy())
        assert np.allclose(a, np.maximum(latent, 0.0))                          # floored at zero: the loss
        for k, v in p["others"].items():                                        # the others: fresh draws
            assert not np.allclose(v, ans["_components"][k])
    if gauge == "11124500":
        assert (ans["_truth"] == 0).mean() > 0.1                                # zero flow present
        a = F.to_analysis(data.formulations["S_i"].to_numpy())
        assert ((a == 0) != (ans["_truth"] == 0)).mean() > 0.01                 # not where the truth is zero


def test_the_others_are_independent_of_the_true_components_on_average(types):
    # Independent by construction (separate draws). The components persist for months (11124500's smooth part:
    # 89 days), so one record's sample correlation is wide; its mean over realizations and pairs is near zero.
    rs = []
    for seed in range(8):
        data, ans = F.fs_structure(types["11124500"], DATES, 100 + seed, "composites", sizes=SIZES)
        rs += [np.corrcoef(v, ans["_components"][k])[0, 1] for p in ans["_parts"].values()
               for k, v in p["others"].items()]
    assert abs(np.mean(rs)) < 0.05


def test_the_composite_is_the_mean_of_the_specialists_flows(types):
    data, ans = F.fs_structure(types["01139000"], DATES, 4, "composites", sizes=SIZES)
    f = data.formulations
    assert np.allclose(f["B"], (f["S_s"] + f["S_i"] + f["S_b"]) / 3)
    assert ans["equivalent"][0] == ["S_s", "S_i", "S_b"] and len(ans["equivalent"]) == 4


def test_the_near_copy_differs_from_its_original_by_a_lognormal_of_its_step(types):
    for step, sd in enumerate(SIZES["near_copy_sd"]):
        data, ans = F.fs_structure(types["01139000"], DATES, 5, "near_copies", step=step, sizes=SIZES)
        f = data.formulations
        ok = f["S_i"] > 0
        r = np.log(f["S_i_copy"][ok] / f["S_i"][ok])
        assert abs(r.std() - sd) < 0.15 * sd and ans["sources"] == {"S_i_copy": "S_i"}


def test_the_redundant_formulations_are_their_series_times_mean_one_noise(types):
    data, ans = F.fs_structure(types["01139000"], DATES, 6, "composites", sizes=SIZES)
    f = data.formulations
    level = (f["S_s"] + f["S_i"] + f["S_b"]) / 3
    for name, base in (("R1", f["S_s"]), ("R2", level)):
        ratio = (f[name] / base)[base > 0]
        assert abs(ratio.mean() - 1) < 0.05 and ratio.min() > 0
    one, a1 = F.fs_structure(types["01139000"], DATES, 6, "one_informative", sizes=SIZES)
    assert a1["members"] == ["S_i"] and abs((one.formulations["R1"] / one.formulations["S_i"]).mean() - 1) < 0.05


def test_a_fractional_member_has_its_set_correlation_with_its_component(types):
    bt = types["01139000"]
    assert abs(F.additive_sd(0.5, 1.0)) == 0.0 and abs(F.additive_sd(0.36, 0.6) - 0.36 ** 0.5 * (1 / 0.36 - 1) ** 0.5) < 1e-12
    data, ans = F.fs_structure(bt, DATES, 7, "fractional", sizes=SIZES)
    for name, c in (("C_i", "inter"), ("C_b", "base")):
        r = np.corrcoef(F.to_analysis(data.formulations[name].to_numpy()), ans["_components"][c])[0, 1]
        assert abs(r - SIZES["fractional_rho"][c]) < 0.05
    assert ans["nulls"] == ["R1", "R2", "T0"]


def test_shared_errors_share_one_error_series(types):
    data, ans = F.fs_structure(types["01139000"], DATES, 8, "shared_errors", sizes=SIZES)
    err = {n: p["own"] - ans["_components"][{"S_s": "fast", "S_i": "inter", "S_b": "base"}[n]]
           for n, p in ans["_parts"].items()}
    assert abs(np.corrcoef(err["S_i"], err["S_b"])[0, 1] - 1) < 1e-9          # the same series, scaled
    assert "T0" in ans["nulls"]


def test_the_independent_truth_draws_share_only_the_season(types):
    data, ans = F.fs_structure(types["01139000"], DATES, 9, "all_null", sizes=SIZES)
    m = ans["_season"][0]
    o = anomaly(data.obs, m)
    for k in ("T0a", "T0b"):
        assert abs(np.corrcoef(anomaly(data.formulations[k], m), o)[0, 1]) < 0.1
    assert ans["members"] == [] and ans["nulls"] == ["T0a", "T0b", "R1"]


def test_every_structure_builds_and_is_reproducible(types):
    for name in F.STRUCTURES:
        a, _ = F.fs_structure(types["11124500"], DATES, 10, name, sizes=SIZES)
        b, _ = F.fs_structure(types["11124500"], DATES, 10, name, sizes=SIZES)
        assert set(a.formulations) == set(b.formulations)
        assert all(np.array_equal(a.formulations[k], b.formulations[k]) for k in a.formulations)
        assert np.array_equal(a.obs, b.obs)


def test_the_size_measure_is_the_anomaly_correlation_on_the_analysis_scale():
    from validation.synthetic.fs_sizes import anomaly_corr
    rng = np.random.default_rng(0)
    dates = pd.date_range("2000-01-01", periods=3650, freq="D")
    season = 2 + np.sin(2 * np.pi * np.arange(3650) / 365.25)
    a = season + rng.normal(size=3650) * 0.3
    b = a + rng.normal(size=3650) * 0.3                         # analysis-scale series; flows are their squares
    assert abs(anomaly_corr(a ** 2, b ** 2, dates) - 1 / np.sqrt(2)) < 0.03
    assert anomaly_corr(a ** 2, a ** 2, dates) > 0.999999


def test_the_fs_runner_lists_its_runs_and_records():
    from validation.synthetic import fs_c11 as R
    d = R.record_dates(20)
    assert d[0] == pd.Timestamp("1980-10-01") and d[-1] == pd.Timestamp("2000-09-30")
    t = R.tasks(["01139000"], 1, 2, 20, ["uncensored", "censored"], ["near_copies", "all_null"], {})
    assert len(t) == 2 * (2 * 2 + 2)                         # seeds x (near-copy steps x modes + all-null modes)
    assert [x[1] for x in t] == sorted(x[1] for x in t)       # every structure of a seed before the next seed
    done = {tuple(str(v) for v in t[0][:6])}
    assert len(R.tasks(["01139000"], 1, 2, 20, ["uncensored", "censored"], ["near_copies", "all_null"], {},
                       done)) == len(t) - 1

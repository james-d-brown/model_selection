"""The published comparators of G.8 (validation.c11.comparators): the efficiencies, each rule's set, and the
summary's rates. gumboot itself runs in R; its call is checked here only where R and gumboot are installed."""
import shutil
import subprocess

import json

import numpy as np
import pandas as pd
import pytest

from validation.c11 import comparators as C


def test_the_efficiencies_follow_their_definitions():
    rng = np.random.default_rng(0)
    obs = rng.gamma(2.0, 1.0, 500)
    assert C.nse(obs, obs) == 1.0 and abs(C.nse(obs, np.full(500, obs.mean()))) < 1e-12
    assert C.nnse(obs, obs) == 1.0 and abs(C.nnse(obs, np.full(500, obs.mean())) - 0.5) < 1e-12
    assert abs(C.kge(obs, obs) - 1.0) < 1e-12
    # a simulation twice the observations: r = 1, alpha = 2, beta = 2, so KGE = 1 - sqrt(2)
    assert abs(C.kge(obs, 2 * obs) - (1 - np.sqrt(2))) < 1e-12


def test_each_rule_keeps_what_it_should():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2000-10-01", periods=400, freq="D")
    obs = rng.gamma(2.0, 1.0, 400) + 0.1
    forms = {"good": obs * 1.01, "close": obs + rng.normal(0, 0.05, 400), "poor": rng.gamma(2.0, 1.0, 400) + 0.1}
    seen = []
    def p05(d, o, s, seed):
        seen.append((len(d), seed))
        return C.kge(o, s) - 0.05, None                 # a stand-in 5th percentile, just below the best
    out = C.apply_rules(dates, obs, forms, 7, p05)
    assert out["best"][0] == ["good"]
    assert out["margin"][0] == ["close", "good"]        # within 0.2 of the best normalized efficiency
    k = {f: C.kge(obs, v) for f, v in forms.items()}
    assert set(out["equivalent_q"][0]) == {"good", "close"} and out["equivalent_q"][1] == max(k, key=k.get)
    assert out["equivalent_inv_q"][0] is not None and seen == [(400, 7), (400, 7)]


def test_a_realization_gumboot_cannot_score_has_no_set():
    dates = pd.date_range("2000-10-01", periods=50, freq="D")
    obs = np.linspace(1, 2, 50)
    out = C.apply_rules(dates, obs, {"a": obs, "b": obs * 1.1}, 1, lambda *a: (None, "fewer than 10 years"))
    assert out["equivalent_q"][0] is None and "fewer than 10 years" in out["equivalent_q"][3]
    assert out["margin"][0] is not None


def test_the_summary_counts_members_redundant_formulations_and_copies():
    key = {"basin": "1", "seed": 1, "years": 20, "structure": "near_copies", "step": 0}
    t = pd.DataFrame([{**key, "rule": "best", "kept": "S_i_copy", "error": None},
                      {**key, "seed": 2, "rule": "best", "kept": "S_i;S_i_copy;S_s;S_b", "error": None},
                      {**key, "seed": 3, "rule": "best", "kept": None, "note": "no set: fewer than 10 years",
                       "error": None}], columns=C.COLUMNS)
    runs = pd.DataFrame([{**key, "seed": s, "basin": "00000001", "members": "S_s;S_i;S_b"} for s in (1, 2, 3)])
    s = C.summary(t, runs)
    row = s[(s.basin == "00000001") & (s.rule == "best")].iloc[0]
    assert row.realizations == 2 and row.excluded == 1 and row.keeps_every_member == 0.5 and row.drops_a_member == 0.5
    assert row.keeps_a_redundant == 1.0 and row.keeps_both_copies == 0.5


@pytest.mark.skipif(shutil.which("Rscript") is None or subprocess.run(
    ["Rscript", "-e", "library(gumboot)"], capture_output=True).returncode != 0, reason="R with gumboot not installed")
def test_gumboot_gives_a_5th_percentile_below_the_full_record_efficiency():
    rng = np.random.default_rng(2)
    dates = pd.date_range("1990-10-01", "2010-09-30", freq="D")
    obs = rng.gamma(2.0, 1.0, len(dates)) + 0.1
    sim = obs * rng.lognormal(0, 0.3, len(dates))
    p, err = C.gumboot_p05(dates, obs, sim, 1)
    assert err is None and p < C.kge(obs, sim)


def test_only_the_structures_of_total_flow_are_summarized():
    key = {"basin": "1", "seed": 1, "years": 20, "step": 0, "rule": "best", "error": None}
    t = pd.DataFrame([{**key, "structure": "fractional", "kept": "R2"}, {**key, "structure": "all_null", "kept": "N0a"},
                      {**key, "structure": "shared_errors", "kept": "S_i"}], columns=C.COLUMNS)
    runs = pd.DataFrame([{**key, "basin": "00000001", "structure": st, "members": m} for st, m in
                         (("fractional", "C_s;C_i;C_b"), ("all_null", ""), ("shared_errors", "S_s;S_i;S_b"))])
    assert set(C.summary(t, runs).structure) == {"shared_errors"}


def test_pic_is_summarized_on_every_structure_with_empty_selections_and_correct_sets():
    key = {"basin": "1", "seed": 1, "years": 20, "step": 0, "rule": "pic", "error": None}
    t = pd.DataFrame([{**key, "structure": "all_null", "kept": None},               # selected nothing: correct
                      {**key, "seed": 2, "structure": "all_null", "kept": "N0a"},
                      {**key, "structure": "composites", "kept": "B;S_i;S_s"},      # an equivalent set
                      {**key, "structure": "fractional", "kept": "C_s;C_i"}], columns=C.COLUMNS)
    eq = [["S_b", "S_i", "S_s"], ["B", "S_i", "S_s"]]
    runs = pd.DataFrame([{**key, "basin": "00000001", "seed": s, "structure": st, "members": m,
                          "correct_sets": json.dumps(c)} for s, st, m, c in
                         ((1, "all_null", "", [[]]), (2, "all_null", "", [[]]), (1, "composites", "S_s;S_i;S_b", eq),
                          (1, "fractional", "C_s;C_i;C_b", [["C_b", "C_i", "C_s"]]))])
    s = C.summary(t, runs).set_index(["structure", "basin"])
    assert s.loc[("all_null", "all"), "realizations"] == 2 and s.loc[("all_null", "all"), "excluded"] == 0
    assert s.loc[("all_null", "all"), "correct_set"] == 0.5 and s.loc[("all_null", "all"), "keeps_a_redundant"] == 0.5
    assert s.loc[("composites", "all"), "correct_set"] == 1.0
    assert s.loc[("fractional", "all"), "correct_set"] == 0.0 and s.loc[("fractional", "all"), "drops_a_member"] == 1.0


def test_a_realization_gives_one_pic_row_with_its_steps():
    from model_selection.io.basin import BasinData
    rng = np.random.default_rng(3)
    idx = pd.date_range("2000-10-01", periods=500, freq="D")
    a, b = rng.gamma(2.0, 1.0, 500), rng.gamma(2.0, 1.0, 500)
    data = BasinData(gage="1", formulations={"a": pd.Series(a, idx), "n": pd.Series(rng.gamma(2.0, 1.0, 500), idx)},
                     obs=pd.Series(a + 0.3 * b, idx))
    rows = C.realization_rows(data, {"members": ["a"]}, 1, rules="pic", rng_key=(1, 20, 0, 0))
    assert [r["rule"] for r in rows] == ["pic", "pic_spaced"] and rows[0]["best"] == "a"
    steps = json.loads(rows[0]["note"])
    assert steps[0]["best"] == "a" and steps[0]["added"] and "a" in rows[0]["kept"].split(";")
    spaced = json.loads(rows[1]["note"])                   # independent days: the lag is short, few days dropped
    assert spaced["dependence_lag"] >= 1 and spaced["samples"] >= 500 // (spaced["dependence_lag"] + 1)
    assert spaced["steps"][0]["best"] == "a"


def test_the_spaced_days_are_at_least_one_dependence_lag_apart_and_the_lag_grows_with_persistence():
    """G.8: the rule's second application uses days one dependence lag apart, as the free-form tier does."""
    rng = np.random.default_rng(5)
    idx = pd.date_range("1990-10-01", periods=3650, freq="D")
    e = rng.normal(size=3650)
    ar = np.empty(3650)
    ar[0] = e[0]
    for t in range(1, 3650):
        ar[t] = 0.97 * ar[t - 1] + e[t]
    lags = {}
    for name, x in (("white", rng.gamma(2.0, 1.0, 3650)), ("persistent", np.exp(0.3 * ar))):
        rows, lag = C.spaced_days(idx, x, {"f": x * rng.lognormal(0, 0.1, 3650)}, np.random.default_rng(0))
        gaps = np.diff((idx[rows] - idx[0]).days)
        assert gaps.min() >= lag and len(rows) >= 3650 // (lag + 1) - 1
        lags[name] = lag
    assert lags["white"] <= 3 < 20 <= lags["persistent"]

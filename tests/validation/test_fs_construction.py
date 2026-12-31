"""The fully synthetic constructions (validation.fully_synthetic.construction) on the committed data: each property is
fixed by the construction itself (Appendix G, G.5.3), so each check is exact or has a stated sampling tolerance."""
import json
import os

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from validation.fully_synthetic import construction as CN
from validation.fully_synthetic import fingerprint as FPR

BASINS = CN.BASINS


@pytest.fixture(scope="module")
def cons():
    return {g: CN.Construction(g) for g in BASINS}


def test_every_committed_construction_loads(cons):
    for g, c in cons.items():
        assert c.names[0] == "QObs" and c.names[1:] == CN.GROUP_A
        assert c.series == c.names + ["R1", "R2", "N0"]
        assert c.kind == ("censored" if g == "11124500" else "gaussian")
        assert c.transition.shape == (CN.N_DAYS, len(c.names), len(c.names))


def test_transition_keeps_each_days_law(cons):
    # Z_t = A_d Z_t-1 + L_d e_t keeps Var(Z_t) = M0(d) exactly when M0(d) - A_d M0(d-1) A_d' is a valid covariance
    for g, c in cons.items():
        m = len(c.names)
        M0 = c.fit.corr()[:, :m, :m]
        for d in range(CN.N_DAYS):
            S = M0[d] - c.transition[d] @ M0[d - 1] @ c.transition[d].T
            assert np.allclose(S, S.T, atol=1e-12)
            assert np.linalg.eigvalsh((S + S.T) / 2).min() > -1e-9, (g, d)


def test_same_day_law_is_a_correlation_matrix(cons):
    for g, c in cons.items():
        C = c.day_corr_all()
        assert np.allclose(np.einsum("dii->di", C), 1.0)
        assert min(np.linalg.eigvalsh(C[d]).min() for d in range(CN.N_DAYS)) > 0, g


def test_own_variance_floor_holds_and_is_recorded(cons):
    for g, c in cons.items():
        z = np.load(os.path.join(CN.DATA, f"{g}.npz"))
        meta = json.loads(str(z["meta"]))
        floor, rule = meta["own_variance_floor"], meta["own_variance_floor_rule"]
        # the rule's value rounded down to 4 decimals (so it never cuts off a target), raised to the verified 0.001
        assert np.isclose(floor, max(np.floor(rule * 1e4) / 1e4, 0.001)), g
        f = c.fit
        common = (np.einsum("dmk,dmk->dm", f.B, f.B) if c.kind == "gaussian"
                  else f.b ** 2 + np.einsum("dml,dml->dm", f.Cg, f.Cg))
        share = f.psi / (f.a ** 2 + common + f.psi)
        assert share.min() >= floor - 1e-9, g


def test_one_time_draws_are_independent_within_a_day(cons):
    # several draws on one calendar day must not repeat (the 29 February rule applies to records only)
    day, Z, wet, Q = CN.one_time_draws(cons["03140000"], 50, 3)
    for d in (0, 100, 200):
        q = Q[day == d, 0]
        assert len(np.unique(q)) == len(q)


def test_one_time_draws_follow_the_days_law(cons):
    # sampling tolerance: the correlation of 4,000 draws has standard error below (1 - r^2) / sqrt(4000) < 0.016
    c = cons["01139000"]
    m = len(c.names)
    rng = np.random.default_rng(0)
    day = np.full(4000, 150)
    Z, _ = CN._scores(c, day, rng, record=False)
    R = np.corrcoef(Z[:, :m].T)
    assert np.abs(R - c.fit.corr()[150, :m, :m]).max() < 0.07


def test_29_february_repeats_28_february(cons):
    dates, Q = CN.realization(cons["07060710"], 4, 1)            # water years 1981-1984: 29 February 1984
    i = dates.get_loc(pd.Timestamp("1984-02-29"))
    m = len(cons["07060710"].names)
    assert np.array_equal(Q[i, :m], Q[i - 1, :m])


def test_realization_reproducible_by_seed(cons):
    c = cons["11124500"]
    d1, a = CN.realization(c, 2, 5)
    d2, b = CN.realization(c, 2, 5)
    _, e = CN.realization(c, 2, 6)
    assert np.array_equal(a, b) and not np.array_equal(a, e)
    assert len(d1) == 730 and d1[0] == pd.Timestamp("1980-10-01")      # water years 1981-1982: no 29 February


def test_persistence_factor_is_refused(cons):
    with pytest.raises(ValueError):
        CN.realization(cons["03140000"], 1, 1, persistence=2.0)


def test_construction_without_transition_is_refused(tmp_path):
    z = dict(np.load(os.path.join(CN.DATA, "03140000.npz")))
    z.pop("transition_A")
    p = tmp_path / "03140000.npz"
    np.savez(p, **z)
    with pytest.raises(ValueError):
        CN.Construction("03140000", str(p))


def test_day_maps_are_strictly_increasing_positive_and_invertible(cons):
    z = np.linspace(-6, 6, 2001)
    for g, c in cons.items():
        for n in c.names:
            for d in (0, 91, 182, 273):
                dm = c.daymap(n, d)
                y = dm.value_z(z)
                assert np.all(y > 0) and np.all(np.diff(y) > 0), (g, n, d)
                p = stats.norm.cdf(z[400:1600])
                assert np.allclose(dm.prob(dm.value(p)), p, atol=1e-9), (g, n, d)


def test_zero_flow_censors_the_own_score(cons):
    c = cons["11124500"]
    rng = np.random.default_rng(1)
    day = np.repeat(np.arange(CN.N_DAYS), 40)
    Z, wet = CN._scores(c, day, rng, record=False)
    for n in ("QObs", "SAC_SMA"):
        j = c.names.index(n)
        thr = stats.norm.ppf(np.clip(c.pzero[n][day], 1e-12, 1 - 1e-12))
        assert np.array_equal(wet[:, j], np.where(c.pzero[n][day] > 0, Z[:, j] >= thr, True))
        Q = c.flows(day, Z[:, :len(c.names)], wet[:, :len(c.names)])
        assert np.array_equal(Q[:, j] == 0, ~wet[:, j])
    for n in c.names:
        if n not in ("QObs", "SAC_SMA"):
            assert not np.any(c.pzero[n] > 0)


def test_zero_share_matches_the_days_zero_probability(cons):
    # 11124500: 2,000 one-time draws on each of 12 days; binomial standard error at most 0.0112
    c = cons["11124500"]
    days = np.arange(0, CN.N_DAYS, 30)
    day = np.repeat(days, 2000)
    _, wet = CN._scores(c, day, np.random.default_rng(2), record=False)
    for n in ("QObs", "SAC_SMA"):
        j = c.names.index(n)
        share = 1 - wet[:, j].reshape(len(days), 2000).mean(1)
        assert np.abs(share - c.pzero[n][days]).max() < 0.05


def test_nulls_relate_to_what_they_copy_exactly(cons):
    for g, c in cons.items():
        C = c.day_corr_all()
        p = len(c.names)
        i1 = c.names.index(c.nulls["r1_member"])
        k1 = 1 / np.sqrt(1 + c.nulls["sigma_r1"] ** 2)
        assert np.allclose(C[:, p, i1], k1)                       # R1 with its member
        assert np.allclose(C[:, p + 2, :p + 2], 0)                # N0 independent of every other series' score
        assert c.nulls["r2_members"] == CN.GROUP_A


def test_zero_answers_see_own_score_censoring(cons):
    from validation.fully_synthetic.zero_answers import ZeroBasin
    zb = ZeroBasin(cons["11124500"])
    assert zb.rO == 1.0 and zb.rF == 1.0


def test_fingerprints_are_stable():
    a = FPR.construction_id("03140000")
    FPR._ids.clear()
    assert FPR.construction_id("03140000") == a
    assert FPR.construction_id("no_such_basin") == "absent"
    assert FPR.answer_code_id() == FPR.answer_code_id()


def test_committed_constructions_match_the_fitting_code(cons):
    # a change to the code that determines a construction makes this fail until the constructions are rebuilt
    for g, c in cons.items():
        assert c.stale() == [], c.stale()
        assert len(c.meta["bench_sha256"]) == 64


def test_a_changed_fitting_code_marks_the_constructions_stale(cons, monkeypatch):
    monkeypatch.setattr(FPR, "build_code_id", lambda: "0" * 16)
    assert cons["03140000"].stale() and "rebuild" in cons["03140000"].stale()[0]


def test_the_study_refuses_stale_constructions(tmp_path, monkeypatch):
    from validation.fully_synthetic import study as ST
    monkeypatch.setattr(FPR, "build_code_id", lambda: "0" * 16)
    with pytest.raises(SystemExit, match="stale"):
        ST.main(["run", "--out", str(tmp_path), "--basins", "03140000", "--seeds", "1", "--years", "1",
                 "--modes", "uncensored", "--starts", "linear", "--workers", "1"])
    assert not (tmp_path / "runs.csv").exists()


def test_fingerprint_ignores_wording_and_sees_code(tmp_path):
    base = 'def f(x):\n    """Doc."""\n    # a comment\n    return x + 1  # trailing\n\n\nY = 2\n'
    variants = {
        "wording": 'def f(x):\n    """Other words,\n    on two lines."""\n\n    return x + 1\n\n\nY = 2   # changed\n',
        "code": 'def f(x):\n    """Doc."""\n    return x + 2\n\n\nY = 2\n',
    }
    p = tmp_path / "m.py"
    p.write_text(base)
    ref, ref_f = FPR._source_tree(str(p)), FPR._source_tree(str(p), ("f",))
    p.write_text(variants["wording"])
    assert FPR._source_tree(str(p)) == ref and FPR._source_tree(str(p), ("f",)) == ref_f
    p.write_text(variants["code"])
    assert FPR._source_tree(str(p), ("f",)) != ref_f
    assert FPR._source_tree(str(p), ("Y",)) == "Y = 2"

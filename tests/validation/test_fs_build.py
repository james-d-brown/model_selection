"""The fitting steps of validation.fully_synthetic.build on small synthetic inputs with known answers (no benchmark
data). The full rebuild of the committed constructions needs the benchmark files: `python -m
validation.fully_synthetic.build check --bench DIR`."""
import numpy as np
import pytest
from scipy import stats

from validation.fully_synthetic import build as B


def test_bivariate_normal_matches_scipy():
    for h, k, r in ((0.25, 0.27, 0.998), (-1.0, 0.5, 0.3), (0.0, 0.0, -0.6), (1.5, -0.2, 0.9)):
        ref = stats.multivariate_normal([0, 0], [[1, r], [r, 1]]).cdf([h, k])
        assert abs(B.bvn_lower(h, k, r) - ref) < 1e-6


def test_contraction_keeps_singular_values_below_one():
    rng = np.random.default_rng(0)
    for scale in (0.1, 1.0, 100.0):
        K = B.contraction(scale * rng.standard_normal((6, 6)))
        assert np.linalg.svd(K, compute_uv=False).max() < 1


def test_rows_respect_the_floor_and_invert():
    rng = np.random.default_rng(1)
    rmax = np.sqrt(1 - 0.01)
    r = B.rows(3 * rng.standard_normal((5, 3)), rmax)
    assert np.all(np.linalg.norm(r, axis=1) < rmax)
    assert np.allclose(B.rows(B.unrows(r, rmax), rmax), r)
    C = B.score_corr(r)
    assert np.allclose(np.diag(C), 1) and np.allclose(C[0, 1:], r[:, 0])
    assert np.linalg.eigvalsh(C).min() > 0


def test_invert_round_trip_and_reach():
    K = np.arange(1, 6)
    coef = np.array([0.8, 0.1, 0.05, 0.02, 0.01])            # sum 0.98: the reach at rho = 1
    for rho in (-0.7, 0.0, 0.4, 0.95):
        r, out = B.invert(coef, float(np.sum(coef * rho ** K)), K)
        assert not out and abs(r - rho) < 1e-12
    assert B.invert(coef, 0.99, K) == (1.0, True)


class _IdentityMaps:
    """A stand-in construction whose day maps return the normal score itself (value = Phi^-1(p))."""
    class _Map:
        def value(self, p, sf=None):
            sf = 1 - p if sf is None else sf
            return np.where(p < 0.5, stats.norm.ppf(p), stats.norm.isf(sf))      # each tail from its accurate side

    def __init__(self, names):
        self.names = names

    def daymap(self, n, d):
        return self._Map()


def test_hermite_map_of_the_identity_is_the_identity():
    c, sd = B.hermite_coefficients(_IdentityMaps(["a", "b"]), K=8, n=4001)
    assert np.allclose(c[:, :, 0], 1, atol=1e-6) and np.allclose(c[:, :, 1:], 0, atol=1e-6)
    assert np.allclose(sd, 1, atol=1e-6)
    C = np.tile(np.array([[1, 0.4], [0.4, 1]]), (365, 1, 1))
    assert np.allclose(B.model_analysis(c, sd, C), C, atol=1e-6)


def test_fit_day_recovers_a_factor_structure_through_the_identity_map():
    rng = np.random.default_rng(2)
    rmax = np.sqrt(1 - 0.01)
    true = B.rows(rng.standard_normal((4, 3)), rmax)
    R = np.tile(B.score_corr(true), (365, 1, 1))
    c = np.zeros((5, 365, 3)); c[:, :, 0] = 1.0
    sd = np.ones((5, 365))
    iu = np.triu_indices(5, 1)
    r, o = B.fit_day(c, sd, R, 0, B.rows(0.3 * rng.standard_normal((4, 3)), rmax), iu, rmax)
    assert np.abs(B.score_corr(r) - R[0]).max() < 1e-6


def test_null_noise_sizing():
    rng = np.random.default_rng(3)
    Y = rng.gamma(2.0, 1.0, 200000)
    eta = B.gamma_noise(Y, rng)
    assert abs(eta.mean() - 1) < 0.01 and eta.min() > 0
    day = np.repeat(np.arange(365), 3)
    x = rng.standard_normal(day.size)
    assert abs(B.corr_ds(x, 2 * x + 5, day) - 1) < 1e-12
    assert abs(B.size(0.5, lambda s: 1 / np.sqrt(1 + s ** 2)) - np.sqrt(3)) < 1e-9


def _camels_record(folder, g, q, dates, area_m2=5.0e7):
    """A basin's forcing file (three header lines: latitude, elevation, area in m2) and USGS streamflow file
    (gauge, year, month, day, flow in cfs, flag), as in CAMELS."""
    (folder / f"{g}_lump_cida_forcing_leap.txt").write_text(f"40.0\n500\n{area_m2}\nYear Mnth Day Hr prcp(mm/day)\n")
    lines = [f"{g} {d.year} {d.month:02d} {d.day:02d} {v:.3f} A" for d, v in zip(dates, q)]
    (folder / f"{g}_streamflow_qc.txt").write_text("\n".join(lines) + "\n")


def test_zero_share_recovers_a_seasonal_zero_probability():
    rng = np.random.default_rng(4)
    dates = __import__("pandas").date_range("1980-10-01", "2010-09-30", freq="D")
    from validation.fully_synthetic.construction import calendar_day
    day = calendar_day(dates)
    wy = dates.year.to_numpy() + (dates.month.to_numpy() >= 10)
    p = 0.4 * (1 + np.cos(2 * np.pi * (day - 220) / 365)) / 2           # dry in August, wet in winter
    zero = (rng.random(day.size) < p).astype(float)
    est = B.zero_share(zero, day, wy)
    truth = 0.4 * (1 + np.cos(2 * np.pi * (np.arange(365) - 220) / 365)) / 2
    assert np.abs(est - truth).max() < 0.06                         # 30 years: binomial noise about 0.016 a day
    assert np.allclose(B.zero_share(np.zeros(day.size), day, wy), 0)


def test_observations_check_reads_a_camels_record(tmp_path):
    import pandas as pd
    from validation.signatures import CFS_TO_M3S
    from validation.synthetic.season_spline import season
    from validation.fully_synthetic.construction import calendar_day
    rng = np.random.default_rng(5)
    dates = pd.date_range("1980-10-01", "2000-09-30", freq="D")
    day = calendar_day(dates)
    cfs = np.exp(1 + np.sin(2 * np.pi * day / 365) + 0.5 * rng.standard_normal(day.size))
    cfs[(dates.month == 8) & (rng.random(day.size) < 0.6)] = 0.0       # intermittent in August
    cfs[100] = -999.0                                                   # a missing day
    cfs = np.round(cfs, 3)                                              # as the file holds it
    _camels_record(tmp_path, "TEST", cfs, dates)
    # the construction's values computed independently from the same record, in mm/day
    q = np.where(cfs >= 0, cfs * CFS_TO_M3S * 86400 / 5.0e7 * 1000, np.nan)
    y = np.sqrt(q)
    wy = dates.year.to_numpy() + (dates.month.to_numpy() >= 10)
    pos = np.isfinite(y) & (y > 0)
    mean, var = season(y[pos], day[pos], wy[pos])

    class Con:
        g = "TEST"
        m, s = {"QObs": np.asarray(mean)}, {"QObs": np.sqrt(var)}
        pzero = {"QObs": B.zero_share(np.where(np.isfinite(y), (y <= 0).astype(float), np.nan), day, wy)}
    dm, ds, dp, ny = B.check_observations(str(tmp_path), Con)
    assert ny == 20 and dm < 1e-6 and ds < 1e-6 and dp < 1e-9
    assert Con.pzero["QObs"][220] > 0.3 and Con.pzero["QObs"][20] < 0.01


def test_the_structure_round_trips_and_resizes_within_the_floor():
    import math
    from validation.fully_synthetic import construction as CN
    for g in ("01139000", "11124500"):
        con = CN.Construction(g)
        rr = B.sameday_rows(con)
        assert np.abs(B.with_rows(con, rr).fit.corr() - con.fit.corr()).max() < 1e-12
        rmax = math.sqrt(1 - float(con.meta["own_variance_floor"]))
        assert np.array_equal(B.resized(rr, rr.shape[2] - 1, rmax), rr)
        assert np.array_equal(B.resized(rr, 1, rmax), rr[..., :2])
        big = B.resized(rr, 4, rmax)
        assert big.shape[2] == 5 and np.linalg.norm(big, axis=2).max() < rmax
        kept = np.linalg.norm(np.concatenate([rr, big[..., rr.shape[2]:]], 2), axis=2) < 0.999 * rmax
        assert np.array_equal(big[..., :rr.shape[2]][kept], rr[kept])     # rows not rescaled keep their loadings


def test_the_heldout_error_is_zero_at_the_structures_own_correlations_and_skips_undefined_entries():
    from validation.fully_synthetic import construction as CN
    con = CN.Construction("03140000")
    c, sd = B.coefficients(con)
    m = len(con.names)
    M = B.model_analysis(c, sd, con.day_corr()[:, :m, :m])
    assert B.heldout_error(con, c, sd, M) < 1e-20
    R = M.copy()
    R[10, 0, 1] = R[10, 1, 0] = np.nan
    R[20, 0, 2] = R[20, 2, 0] = M[20, 0, 2] + 0.1
    assert abs(B.heldout_error(con, c, sd, R) - 0.01) < 1e-12


def test_the_one_se_rule_compares_paired_folds():
    # years differ a lot (common to every number); 2 beats 1 by 2-4 in every year; 3 and 4 equal 2
    base = np.array([226.8, 238.0, 184.6, 103.2, 210.1, 194.1, 103.7, 138.0, 130.6, 134.2])
    gain = np.array([2.1, 2.9, 4.2, 2.3, 3.4, 4.4, 0.7, 3.7, 1.6, 1.8])
    tiny = np.array([0.02, -0.01, 0.03, -0.02, 0.01, 0.0, -0.03, 0.02, 0.01, -0.01])   # 3 and 4: no real gain on 2
    err = {1: base, 2: base - gain, 3: base - gain + tiny, 4: base - gain - tiny}
    chosen, gaps = B.one_se_paired(err)
    assert chosen == 2 and gaps[1][0] > gaps[1][1]
    flat = {1: base, 2: base + np.r_[-0.5, 0.5] .repeat(5)}         # no consistent gain: the simpler number
    assert B.one_se_paired(flat)[0] == 1

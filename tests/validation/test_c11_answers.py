"""Known answers for C11's omission test (validation.synthetic.c11_answers): exact results the lattice must
reproduce, its bounds, its refinement, and its independence of the selection method."""
import os
import subprocess
import sys

import numpy as np
import pytest

from validation.synthetic import c11_answers as K


def _par(shares, skews, m_over_s=3.0, obs_sd=0.05):
    s = np.full(K.N_DAYS, 2.0)
    return {"gauge": "test", "shares": shares, "skews": skews, "m": m_over_s * s, "s": s, "loss": 0.0,
            "obs_sd": obs_sd, "zero_share": 0.0}


def test_gaussian_components_give_the_exact_posterior_moment_and_nonlinear_equals_linear(monkeypatch):
    """Gaussian X_j and E_j: E[X | X + E] = w_j (X + E), so A_j = w_j^2 exactly; the conditional means are linear,
    so the nonlinear share equals the linear one for any measurement error."""
    par = _par({"fast": 0.2, "inter": 0.5, "base": 0.3}, {"fast": 0.0, "inter": 0.0, "base": 0.0}, obs_sd=0.3)
    A = K.posterior_second_moments(par, 0.005)
    for c, w in par["shares"].items():
        assert A[c] == pytest.approx(w * w, rel=1e-5)
    monkeypatch.setattr(K, "floor_can_bind", lambda p: False)       # Gaussian support is unbounded
    lin, nl = K.linear_base(par), K.nonlinear_base(par, A={c: w * w for c, w in par["shares"].items()})
    for c in par["shares"]:
        assert nl[c] == pytest.approx(lin[c], rel=1e-12)


def test_the_linear_share_has_its_closed_form():
    """With uncorrelated specialists, rho^2_j = (s^2 w_j)^2 / (s^2 (Var O - s^2 sum_{k != j} w_k^2)), pooled."""
    par = _par({"fast": 0.1, "inter": 0.6, "base": 0.3}, {"fast": 2.0, "inter": 3.0, "base": 1.0})
    lin = K.linear_base(par)
    vo, s2 = np.mean(K._var_obs(par)), 4.0
    for c, w in par["shares"].items():
        rest = sum(v * v for k, v in par["shares"].items() if k != c)
        assert lin[c] == pytest.approx((s2 * w) ** 2 / (s2 * (vo - s2 * rest)), rel=1e-10)


def test_the_posterior_moment_lies_between_the_linear_projection_and_the_component_variance():
    par = _par({"fast": 0.011, "inter": 0.888, "base": 0.101}, {"fast": 3.2, "inter": 4.2, "base": 0.97})
    for c, a in K.posterior_second_moments(par, 0.01).items():
        w = par["shares"][c]
        assert w * w <= a <= w


def test_each_cell_carries_its_exact_probability_and_first_moment():
    origin, p, m1 = K.cells(4.0, 0.9, 0.01)                # shape 0.25: an unbounded density at the lower bound
    assert origin == pytest.approx(-0.9 * 2 / 4.0)          # the lattice starts at the bound, -2/k sd
    assert p.sum() == pytest.approx(1.0, abs=1e-12) and m1.sum() == pytest.approx(0.0, abs=1e-9)
    lo = origin + 0.01 * np.arange(p.size)
    inside = p > 1e-300
    mean = m1[inside] / p[inside]
    assert np.all(mean >= lo[inside] - 1e-9) and np.all(mean <= lo[inside] + 0.01 + 1e-9)


def test_halving_the_lattice_converges_in_one_direction_and_the_tolerance_is_small():
    par = _par({"fast": 0.011, "inter": 0.888, "base": 0.101}, {"fast": 3.2, "inter": 4.2, "base": 0.97})
    for c in par["shares"]:
        out = K.converge(lambda h: K.posterior_second_moment(par, c, h), 0.02, 5)
        v = np.diff([x for _, x in out["sequence"]])
        assert np.all(np.sign(v) == np.sign(v[0])) and np.all(np.abs(v[1:]) < 0.75 * np.abs(v[:-1]))
        assert out["tolerance"] < 1e-3 * out["value"]


def test_the_answers_import_nothing_from_the_selection_method():
    code = ("import sys; from validation.synthetic import c11_answers as K; p = K.basin('03140000'); "
            "K.linear_base(p); K.nonlinear_base(p, 0.02); "
            "print(any(m == 'model_selection' or m.startswith('model_selection.') for m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_the_composite_mean_matches_the_noncentral_chi_mean_for_gaussian_specialists():
    """Gaussian components: S_k = rho + Y_k independent N(rho, 1), so sqrt(3) B is a noncentral chi variable with
    3 degrees of freedom and noncentrality rho sqrt(3), whose mean is exact. Both forms of the identity agree."""
    from scipy.special import erf
    par = {"gauge": "g", "shares": {"fast": 0.2, "inter": 0.5, "base": 0.3},
           "skews": {"fast": 0.0, "inter": 0.0, "base": 0.0}}
    p, y, mu = K.sum_lattice(par, 0.005)
    for rho in (0.5, 1.5, 3.0):
        lam = rho * np.sqrt(3)
        exact = (np.sqrt(2 / np.pi) * np.exp(-lam ** 2 / 2) + (lam + 1 / lam) * erf(lam / np.sqrt(2))) / np.sqrt(3)
        a, b = K.b_moments_std(rho, p, y, mu), K.b_moments_std(rho, p, y, mu, form="derivative")
        assert a["B"] == pytest.approx(exact, rel=1e-5) and b["B"] == pytest.approx(exact, rel=1e-5)
        for key in a:
            assert a[key] == pytest.approx(b[key], rel=1e-8)


def test_the_composite_moments_follow_the_construction_and_the_interpolation_in_rho_is_exact():
    par = K.basin("03140000")
    M24, M32 = K.b_moments(par, 0.01, 24), K.b_moments(par, 0.01, 32)
    for key in M24:
        assert np.allclose(M24[key], M32[key], rtol=1e-10, atol=0)
    # E[B]^2 <= E[B^2] = m^2 + s^2, and B rises with each specialist (a positive covariance)
    assert np.all(M24["B"] ** 2 <= par["m"] ** 2 + par["s"] ** 2)
    assert np.all(M24["BS"] > par["m"] * M24["B"])          # B rises with each specialist


def test_the_arc_moment_is_bounded_and_converges_as_the_lattice_narrows():
    """N = E[E[mu_a + mu_b | R]^2] lies between 0 and E[(mu_a + mu_b)^2] = A_a + A_b (the conditional mean given the
    whole pair), and the lattice refinement converges in one direction."""
    par = K.basin("03140000")
    rho = float(np.median(par["m"] / par["s"]))
    vals = []
    for h in (0.04, 0.02, 0.01):
        p, y, mu = K.sum_lattice(par, h)
        N = K.arc_moment_std(rho, p, y, mu["inter"], mu["fast"], h)
        A = {c: float(np.sum(p * mu[c] ** 2)) for c in mu}
        assert 0 < N < A["inter"] + A["fast"]
        vals.append(N)
    d = np.diff(vals)
    assert np.sign(d[0]) == np.sign(d[1]) and abs(d[1]) < 0.75 * abs(d[0])


def test_given_the_composite_and_one_part_the_two_remaining_parts_carry_the_same_information():
    """Given (B, S_b), either of S_s and S_i determines the other, so each adds the same share."""
    out = K.nonlinear_composite_sets(K.basin("03140000"), 0.04, nodes=6)
    assert out[("B for fast", "inter")] == pytest.approx(out[("B for inter", "fast")], rel=1e-12)
    assert out[("B for inter", "base")] == pytest.approx(out[("B for base", "inter")], rel=1e-12)


def test_the_free_form_share_reaches_the_exact_gaussian_value_as_the_measurement_error_vanishes(monkeypatch):
    """Gaussian components and a small multiplicative error: the conditional mutual information tends to
    0.5 log(Var(T | S_-j) / Var(T | S)), with Var(X_k | S_k) = w_k (1 - w_k)."""
    monkeypatch.setattr(K, "floor_can_bind", lambda p: False)
    w = {"fast": 0.2, "inter": 0.5, "base": 0.3}
    V = lambda obs: sum(w[c] * (1 - w[c]) if c in obs else w[c] for c in w)
    par = {"gauge": "g", "shares": w, "skews": {c: 0.0 for c in w}, "m": np.full(K.N_DAYS, 20.0),
           "s": np.ones(K.N_DAYS), "loss": 0.0, "obs_sd": 0.001, "zero_share": 0.0}
    out = K.free_form_base(par, h=0.02, n_nodes=10, rho_nodes=1)
    for c in w:
        exact = 0.5 * np.log(V([o for o in w if o != c]) / V(list(w)))
        assert out[c] == pytest.approx(exact, rel=2e-3)


def test_the_exact_posterior_means_agree_with_a_fine_lattice():
    par = K.basin("03140000")
    L = K._Lattices(par, 0.02)
    p, y, mu = K.sum_lattice(par, 0.01)
    for yv in (-0.8, 0.0, 1.0, 3.0):
        i = int(np.argmin(abs(y - yv)))
        for j in L.comps:
            q, v = L.posterior(j, y[i])
            assert abs(q @ v - mu[j][i]) < 2e-3


def test_the_arc_mixture_mean_agrees_with_binning_the_lattice_pairs_on_r():
    par = K.basin("03140000")
    L = K._Lattices(par, 0.02)
    p, y, mu = K.sum_lattice(par, 0.01)
    k = p > 1e-15
    x = 1.9
    sa = x + y[k]
    r = np.sqrt(sa[:, None] ** 2 + sa[None, :] ** 2)
    g = mu["inter"][k][:, None] + mu["base"][k][None, :]
    w = p[k][:, None] * p[k][None, :]
    for rr in np.sqrt(2) * sa.min() + np.array([0.1, 0.6, 1.5, 4.0]):
        kk = np.abs(r - rr) < 0.005
        binned = (w[kk] * g[kk]).sum() / w[kk].sum()
        assert abs(K._arc_mixture(L, "inter", "base", x, rr, 16)[2] - binned) < 3e-3


def test_the_censored_answers_reach_the_uncensored_ones_as_the_censoring_quantile_vanishes():
    # censoring at a quantile below the support leaves every series uncensored, so each tier's censored answer
    # (without the censored-mean regressor, which the uncensored linear answer does not take) must equal the
    # uncensored one on the same days
    par = K.basin("03140000")
    days = K._days(2)
    p2 = dict(par, m=par["m"][days], s=par["s"][days])
    lin, nl = K.linear_base(p2), K.nonlinear_base(p2, h=0.01)
    out = K.censored_moment_tiers(par, h=0.02, n_grid=48, n_days=2, quantile=1e-6, censored_mean=False)
    for c in ("inter", "base"):
        assert abs(out["nonlinear"][c] / nl[c] - 1) < 0.02
        assert abs(out["linear"][c] / lin[c] - 1) < 0.06
    ff = K.censored_base(par, h=0.02, n_nodes=10, n_above=10, n_days=2, quantile=1e-6)["free_form"]
    base = K.free_form_base(p2, h=0.02, n_nodes=10, rho_nodes=2)
    for c in ("inter", "base"):
        assert abs(ff[c] / base[c] - 1) < 0.02


def test_the_one_informative_member_matches_its_closed_forms_and_its_censored_limit():
    par = K.basin("03140000")
    days = list(map(int, K._days(4)))
    p2 = dict(par, m=par["m"][days], s=par["s"][days])
    lin = np.sum(p2["s"] ** 2 * par["shares"]["inter"]) ** 2 / (np.sum(K._var_obs(p2)) * np.sum(p2["s"] ** 2))
    A = K.posterior_second_moments(p2, 0.01)
    nl = np.sum(p2["s"] ** 2 * A["inter"]) / np.sum(K._var_obs(p2))
    u = K.one_informative(par, days=days)
    assert abs(u["linear"] / lin - 1) < 2e-3 and abs(u["nonlinear"] / nl - 1) < 2e-3
    c = K.one_informative(par, days=days, censored=True, quantile=1e-6)
    for k in u:
        assert abs(c[k] / u[k] - 1) < 1e-3


def test_with_gaussian_components_the_fractional_nonlinear_share_is_the_linear_one(monkeypatch):
    # Gaussian components and Gaussian errors make every posterior mean linear in its member, so the nonlinear
    # tier's share equals the linear tier's closed form
    monkeypatch.setattr(K, "_require_no_floor", lambda p: None)
    par = K.basin("03140000")
    g = dict(par, skews={c: 0.0 for c in par["skews"]})
    out = K.fractional_sets(g, {"fractional_rho": {"fast": 0.7, "inter": 0.9, "base": 0.8}}, free_form=False)
    for c in out["linear"]:
        assert abs(out["nonlinear"][c] / out["linear"][c] - 1) < 0.01


def test_the_censored_fractional_answers_reach_the_uncensored_ones_as_the_censoring_quantile_vanishes():
    par = K.basin("03140000")
    sz = {"fractional_rho": {"fast": 0.7, "inter": 0.9, "base": 0.8}}
    days = list(map(int, K._days(2)))
    u = K.fractional_sets(dict(par, m=par["m"][days], s=par["s"][days]), sz, n_nodes=8, rho_nodes=2)
    c = K.censored_fractional(par, sz, days=days, quantile=1e-6, censored_mean=False, n_grid=48, n_band=0)
    for j in ("inter", "base"):
        assert abs(c["free_form"][j] / u["free_form"][j] - 1) < 0.01
        assert abs(c["linear"][j] / u["linear"][j] - 1) < 0.02
        assert abs(c["nonlinear"][j] / u["nonlinear"][j] - 1) < 0.03


def test_shared_errors_reduce_to_the_base_set_as_the_shared_error_vanishes():
    par = K.basin("03140000")
    tiny = {"shared_rho": {"fast": 0.99999, "inter": 0.99999, "base": 0.99999}}
    lin, base = K.shared_linear(par, tiny), K.linear_base(par)
    for c in lin:
        assert abs(lin[c] - base[c]) < 1e-4          # r = 0.99999 leaves sigma^2 = 2e-5 w
    ff = K.shared_free_form(par, tiny, n_nodes=8, n_eps0=2, n_eps=9, rho_nodes=2)
    for c, ref in (("inter", 0.514), ("base", 0.252)):
        assert abs(ff[c] / ref - 1) < 0.01


def test_with_gaussian_components_the_shared_errors_nonlinear_share_is_the_linear_one(monkeypatch):
    # the common error makes the members dependent; with Gaussian components every posterior mean, mixed over the
    # common error, is still linear in the members, so the nonlinear share equals the closed-form linear one
    monkeypatch.setattr(K, "_require_no_floor", lambda p: None)
    par = K.basin("03140000")
    g = dict(par, skews={c: 0.0 for c in par["skews"]})
    sz = {"shared_rho": {"fast": 0.6, "inter": 0.9, "base": 0.8}}
    lin, nl = K.shared_linear(g, sz), K.shared_nonlinear(g, sz, n_grid=60, n_eps0=12, n_eps=81)
    for c in lin:
        assert abs(nl[c] - lin[c]) < 2e-4 + 0.01 * lin[c]


def test_two_independent_censored_calculations_agree_when_the_shared_error_vanishes():
    # the base set's censored routine and the shared-errors censored routine are written separately; with a
    # vanishing shared error they must agree under real censoring (this caught the rescaled upper-tail masses, 22 Dec)
    par = K.basin("03140000")
    tiny = {"shared_rho": {"fast": 0.99999, "inter": 0.99999, "base": 0.99999}}
    days = list(map(int, K._days(2)))
    b = K.censored_moment_tiers(par, h=0.02, n_grid=48, n_band=30, days=days)
    c = K.shared_censored_moments(par, tiny, n_grid=40, n_band=12, n_cgrid=16, n_eps0=4, n_eps=15, days=days)
    assert abs(c["nonlinear"]["inter"] / b["nonlinear"]["inter"] - 1) < 0.01
    assert abs(c["linear"]["inter"] / b["linear"]["inter"] - 1) < 0.01
    assert abs(c["nonlinear"]["base"] / b["nonlinear"]["base"] - 1) < 0.06
    assert abs(c["linear"]["base"] - b["linear"]["base"]) < 5e-4


def test_the_near_copy_answers_reach_their_limits():
    # a vanishing copy error: S_i adds nothing given the copy, and the joint answer is S_s's own (base set)
    par = K.basin("03140000")
    r = K.near_copy_answers(par, 1e-6, n_y=12, n_zeta=6, rho_nodes=1)
    assert r["linear"]["K1"] < 1e-9 and r["nonlinear"]["K1"] < 1e-9
    assert abs(r["linear"]["K2"] - K.linear_base(par)["fast"]) < 5e-5
    ff = K.near_copy_free_form(par, 1e-6, n_nodes=5, n_zeta=3, rho_nodes=1)
    assert ff["K1"] < 1e-6 and abs(ff["K2"] / 0.0057 - 1) < 0.1


def test_the_censored_near_copy_nonlinear_answer_reaches_the_uncensored_one():
    # two routines written separately: censored at a vanishing quantile against the uncensored exact one, one day
    par = K.basin("03140000")
    p1 = dict(par, m=par["m"][[0]], s=par["s"][[0]])
    ref = K.near_copy_answers(p1, 0.047372, n_y=32, n_zeta=8, rho_nodes=1)["nonlinear"]["K2"]
    v = K.near_copy_censored_nonlinear(par, 0.047372, ("base",), days=[0], quantile=1e-6, n_grid=44, n_band=0,
                                       n_y=16, n_zeta=8)
    assert abs(v / ref - 1) < 0.03


def test_the_fitted_parts_stamp_depends_on_the_content_not_on_line_endings(tmp_path, monkeypatch):
    from validation.synthetic import generator as G
    a, c = tmp_path / "basin_stats.json", tmp_path / "shares.csv"
    a.write_bytes(open(G.DATA, "rb").read().replace(b"\n", b"\r\n"))
    c.write_bytes(open(G.ROLE_SHARES, "rb").read().replace(b"\n", b"\r\n"))
    ref = G.data_stamp(G.DATA)
    monkeypatch.setattr(G, "ROLE_SHARES", str(c))
    assert G.data_stamp(str(a)) == ref


def test_loading_stops_rather_than_refits_when_the_fitted_parts_do_not_belong_to_the_statistics(tmp_path):
    import json
    import shutil
    from validation.synthetic import generator as G
    d = tmp_path / "data"
    d.mkdir()
    shutil.copy(G.DATA, d / "basin_stats.json")
    parts = json.load(open(os.path.join(os.path.dirname(G.DATA), "fitted_parts.json")))
    parts["stamp"] = "not these statistics"
    (d / "fitted_parts.json").write_text(json.dumps(parts))
    with pytest.raises(RuntimeError):
        G.load_types(str(d / "basin_stats.json"))

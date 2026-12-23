"""Synthetic basin series for the known-answer tests (docs/methods.md, G.5.3): one basin's flow on the analysis
scale (the square root of flow), built from independent components whose statistics are set from the basin's
synthetic truth (basin_stats.py; data/basin_stats.json; data/component_shares.csv).

Construction, for calendar day d(t):
  T(t) = max(m(d) + s(d) * sum_r sqrt(w_r) U_r(t) - L, 0)    the synthetic truth on the analysis scale; flow T^2
  O(t) = T(t) * w(t)                                         the synthetic observations on the analysis scale
- Roles r (PARTS: fast, smooth, slow, white). Each SAC-SMA component that carries flow (fast runoff, interflow,
  baseflow) fills one role, with its share w_r of the variance on the analysis scale; a component whose share is
  at or below zero carries no flow of its own and is omitted (component_roles). assign_roles puts a chosen
  component in the candidate's role.
- U_r = Gamma_k_r(G_r): a standardized gamma (Pearson type III) transform of a unit-variance Gaussian series G_r,
  with skewness k_r, lambda times the component's SAC-SMA skewness (BasinType.skew). The G_r are independent
  copies of one dependence structure, the sum of a fast and a slow AR(1), an AR(2) with a double root and white
  noise (role_gaussian; its shares and time scales from fit_dynamics), fitted so that the transformed sum has the
  basin's autocorrelation. Each transform's effect on the autocorrelation is exact from its Hermite expansion
  (Grigoriu, 1995), and each lag is weighted by its sampling precision (Bartlett, 1946).
- m, s and lambda. In a perennial basin: the basin's seasonal cycles of the mean (harmonics of the calendar day)
  and of the spread (log-link fit), and lambda gives the sum the basin's skewness (third cumulants add). In a
  basin with zero flow: the latent series' own shift and scale on each calendar day (m_day, s_day), lambda the
  generalized-method-of-moments compromise between the zero-flow share and the skewness, and the dependence
  fitted by simulation so that the censored series has the basin's autocorrelation (fit_censored).
- L: 0, except in a basin with zero flow that has not been fitted under censoring, where it is the quantile of
  the uncensored sum at the zero-flow share (basin_loss).
- w(t): measurement error, independent of everything else: exp(sigma_O A(t) / 2 - sigma_O^2 / 8), with A a
  unit-variance Gaussian AR(1) with the lag-one autocorrelation of the basin's log error, and sigma_O the basin's
  log standard deviation of the observations over the truth on the flow scale, so that w has mean one.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import gamma as gamma_dist, norm

DATA = os.path.join(os.path.dirname(__file__), "data", "basin_stats.json")
FIT_VERSION = "roles-2"          # the fitted parts' cache is refitted when this changes
PARTS = ("fast", "smooth", "slow", "white")


@dataclass
class BasinType:
    gauge: str
    group: str
    days: int
    mean_coefs: np.ndarray
    logvar_coefs: np.ndarray
    shares: dict            # the case roles' shares of the variance, keyed by PARTS (assign_roles)
    scales: dict            # time scales of the Gaussian dynamics every role shares (fit_dynamics)
    skew_anom: float
    zero_share: float
    obs_log_sd: float
    obs_log_lag1: float
    target: dict            # every measured statistic, for the checks
    acf_rms: float = float("nan")   # rms misfit of the fitted autocorrelation (after the transform)
    # A basin whose synthetic truth is sometimes zero: the latent series' own seasonal mean and spread on each
    # calendar day and the parts' skewness, fitted so that the series censored at zero reproduces the basin's
    # statistics (fit_censored); None in a perennial basin.
    m_day: np.ndarray | None = None
    s_day: np.ndarray | None = None
    censored_fit: dict | None = None
    # The Gaussian dynamics every role shares: the shares of the nested model's structures (fast, smooth, slow,
    # white), each with its time scale in `scales` (fit_dynamics).
    dyn_shares: dict | None = None
    # The SAC-SMA components' shares of the variance on the analysis scale (data/component_shares.csv; at or
    # below zero: absent, the others rescaled to sum to one) and the component in the candidate's role.
    roles: dict | None = None
    candidate: str | None = None
    # Each SAC-SMA component's skewness on the analysis scale (data/component_shares.csv), the component in each
    # role (assign_roles) and, in a basin with zero flow, the fitted scale of the skewnesses (fit_censored).
    comp_skew: dict | None = None
    role_comp: dict | None = None
    k_scale: float | None = None

    def role_ratio(self, part: str) -> float:
        """The SAC-SMA skewness of the component in the role `part` (0 for a role the basin does not fill)."""
        c = (self.role_comp or {}).get(part)
        return float(self.comp_skew[c]) if c is not None and self.shares.get(part, 0.0) > 0 else 0.0

    @property
    def skew_scale(self) -> float:
        """lambda: each role's skewness is lambda times its component's SAC-SMA skewness. In a perennial basin
        lambda sum_r w_r^(3/2) k_r = skew_anom, so the sum of the independent roles has the basin's skewness
        (third cumulants add); in a basin with zero flow, the scale fitted under censoring (fit_censored)."""
        if self.k_scale is not None:
            return self.k_scale
        den = sum(self.shares[p] ** 1.5 * self.role_ratio(p) for p in PARTS)
        return max(float(self.skew_anom), 0.0) / den if den > 1e-12 else 0.0

    def skew(self, part: str) -> float:
        """The skewness of the role `part`: its component's SAC-SMA skewness times the basin's scale."""
        return self.skew_scale * self.role_ratio(part)

    def skews(self) -> dict:
        return {p: self.skew(p) for p in PARTS}

    @property
    def part_skew(self) -> float:
        raise AttributeError("the roles' common skewness is retired: each role has its own (BasinType.skew)")


COMPONENTS = ("fast", "inter", "base")       # SAC-SMA's surface and direct runoff, interflow, baseflow
ROLE_SHARES = os.path.join(os.path.dirname(__file__), "data", "component_shares.csv")


def component_skews(gauge: str) -> dict:
    """Each SAC-SMA component's skewness on the analysis scale (data/component_shares.csv)."""
    d = pd.read_csv(ROLE_SHARES, comment="#", dtype={"gauge": str}).set_index("gauge").loc[gauge]
    return {c: float(d[f"skew_{c}"]) for c in COMPONENTS}


def component_roles(gauge: str) -> dict:
    """The basin's SAC-SMA components with a share of the variance above zero, rescaled to sum to one: a
    component at or below zero carries no flow of its own and fills no role."""
    d = pd.read_csv(ROLE_SHARES, comment="#", dtype={"gauge": str}).set_index("gauge").loc[gauge]
    sh = {c: max(float(d[c]), 0.0) for c in COMPONENTS}
    tot = sum(sh.values())
    return {c: v / tot for c, v in sh.items() if v > 0}


def assign_roles(bt: "BasinType", candidate: str) -> "BasinType":
    """A copy of the basin with `candidate` (one of its components) in the candidate's role: of the other two
    components the larger is the selected set and the smaller the rest (forward selection selects the larger
    first). The roles map onto the shares the cases use: fast the candidate, slow the selected set, smooth the
    rest, white none."""
    import copy
    others = sorted((c for c in bt.roles if c != candidate), key=lambda c: -bt.roles[c])
    out = copy.copy(bt)
    out.shares = {"fast": bt.roles[candidate], "slow": bt.roles[others[0]] if others else 0.0,
                  "smooth": bt.roles[others[1]] if len(others) > 1 else 0.0, "white": 0.0}
    out.candidate = candidate
    out.role_comp = {"fast": candidate, "slow": others[0] if others else None,
                     "smooth": others[1] if len(others) > 1 else None, "white": None}
    return out


def rotation_keys(gauge: str, types: dict | None = None) -> list:
    """'gauge:component' for each component that carries flow in the basin: each in the candidate's role."""
    bt = (types or load_types())[gauge]
    return [f"{gauge}:{c}" for c in COMPONENTS if c in bt.roles]


def basin_type(key: str, types: dict | None = None) -> "BasinType":
    """The basin type of a key 'gauge' (the default roles) or 'gauge:component' (that component the candidate)."""
    g, _, c = key.partition(":")
    bt = (types or load_types())[g]
    return assign_roles(bt, c) if c else bt


def skew_of_parts(skew_anom, shares):
    return max(float(skew_anom), 0.0) / sum(w ** 1.5 for w in shares)


_HERMITE = {}


def hermite_coefs(k, n_max=200, nodes=400):
    """b_n^2, n = 1..n_max: squared coefficients of the standardized gamma transform (skewness k) on the
    normalized Hermite polynomials, by Gauss-Hermite quadrature. c_k(rho) = sum_n b_n^2 rho^n; the
    coefficients sum to one less the truncation remainder, which is returned with them."""
    key = round(float(k), 4)
    if key in _HERMITE:
        return _HERMITE[key]
    from scipy.special import roots_hermitenorm
    x, wq = roots_hermitenorm(nodes)
    wq = wq / wq.sum()
    g = gamma_transform(x, k)
    h_prev, h = np.ones_like(x), x.copy()
    b = np.empty(n_max)
    for n in range(1, n_max + 1):
        b[n - 1] = np.sum(wq * g * h)
        h_prev, h = h, (x * h - np.sqrt(n) * h_prev) / np.sqrt(n + 1)
    b2 = b ** 2
    _HERMITE[key] = (b2, max(0.0, 1.0 - b2.sum()))
    return _HERMITE[key]


def transformed_acf(rho, k):
    """c_k(rho): the autocorrelation of the gamma-transformed part whose Gaussian autocorrelation is rho
    (rho >= 0 here). The truncation remainder is carried by rho^(n_max + 1), so c_k(1) = 1. Tabulated
    on a fine grid of rho and interpolated. A negative skewness (the mirror image) has the same squared
    coefficients, so the same autocorrelation."""
    k = abs(k)
    if k <= 1e-6:
        return np.asarray(rho, dtype=float)
    key = ("table", round(float(k), 6))
    if key not in _HERMITE:
        b2, rest = hermite_coefs(k)
        grid = np.linspace(0.0, 1.0, 20001)
        n = np.arange(1, len(b2) + 1)
        _HERMITE[key] = (grid, np.polynomial.polynomial.polyval(grid, np.r_[0.0, b2]) + rest * grid ** (len(b2) + 1))
    grid, table = _HERMITE[key]
    return np.interp(np.clip(rho, 0.0, 1.0), grid, table)


def fit_dynamics(bt: "BasinType", r_target=None):
    """The Gaussian dynamics every role shares: the nested model's shares (fast, smooth, slow, white) and time
    scales of a unit-variance Gaussian process G, such that the gamma transform of G, whose autocorrelation is
    c_k(rho_G(h)) (Hermite expansion; Grigoriu, 1995), has the basin's autocorrelation of standardized anomalies
    at lags 1 to 3 years. Each role is the transform of its own independent copy of G, so the sum of the roles
    has that autocorrelation too (the roles' shares sum to one): the translation approach (Papalexiou, 2018;
    Tsoukalas et al., 2018). Least squares, each lag weighted by the inverse of its sampling standard error
    (Bartlett, 1946), from several starting points, the best kept. Each role has its own skewness k_r
    (BasinType.skew), so the sum's autocorrelation is sum_r w_r c_{k_r}(rho_G)."""
    from scipy.optimize import least_squares
    from validation.synthetic.basin_stats import part_acfs
    ks = [(bt.shares[p], bt.skew(p)) for p in PARTS if bt.shares[p] > 0]
    r = np.asarray(bt.target["acf_std"] if r_target is None else r_target)
    lags = np.arange(1, len(r) + 1)

    def unpack(p):
        e = np.exp(p[:4]); return e / e.sum(), np.exp(p[4:])
    lo = np.r_[[-12] * 4, np.log([0.3, 1.0, 0.3])]
    hi = np.r_[[12] * 4, np.log([5000.0, 500.0, 5000.0])]
    wt = 1.0 / bartlett_se(np.asarray(bt.target["acf_std"]), len(r))   # weighted by each lag's precision
    model = lambda w, t: (lambda rho: sum(wr * transformed_acf(rho, kr) for wr, kr in ks))(w[:3] @ part_acfs(lags, t))
    res = lambda q: wt * (model(*unpack(q)) - r)
    d0 = bt.dyn_shares or bt.shares
    w_g = np.array([max(d0[q], 1e-4) for q in PARTS]); w_g = w_g / w_g.sum()
    starts = [(w_g, [bt.scales[q] for q in PARTS[:3]])]
    starts += [(np.array([0.3, 0.4, 0.29, 0.01]), [tf, ts, tl]) for tf in (1.0, 5.0) for ts in (3.0, 10.0, 40.0)
               for tl in (60.0, 400.0)]
    best = None
    for w0, t0 in starts:
        t0 = np.clip(t0, np.exp(lo[4:]) * 1.001, np.exp(hi[4:]) * 0.999)
        f = least_squares(res, np.r_[np.log(w0), np.log(t0)], bounds=(lo, hi))
        if best is None or f.cost < best.cost:
            best = f
    w, t = unpack(best.x)
    bt.dyn_shares = dict(zip(PARTS, map(float, w)))
    bt.scales = dict(zip(PARTS[:3], map(float, t)))
    bt.acf_rms = float(np.sqrt(np.mean((model(w, t) - r) ** 2)))
    return bt


def _calendar_targets(bt):
    """The basin's seasonal mean and variance of the synthetic truth (analysis scale) on calendar days 0..364."""
    d = np.arange(365)
    M = seasonal_design(d, len(bt.mean_coefs)) @ bt.mean_coefs
    Vr = np.exp(seasonal_design(d, len(bt.logvar_coefs)) @ bt.logvar_coefs)
    return M, Vr


def _part_lattice(s, k, x0, n, h):
    """Probabilities on the nodes x0 + j h (j = 0..n-1) of X = s U, U a standardized gamma variable of skewness
    k >= 0 (Gaussian at k = 0), by local moment matching (Gerber, 1982): the probability of each cell between two
    nodes is split between them so that the cell's mean is kept. The probability below x0 goes to the first
    node; the probability above the last node is left out."""
    x = x0 + h * np.arange(n)
    if k <= 1e-6:
        z = x / s
        F, PM = norm.cdf(z), -s * norm.pdf(z)                   # P(X <= x), E[X; X <= x]
    else:
        a = 4.0 / (k * k)
        g = np.maximum(a + x * np.sqrt(a) / s, 0.0)
        F = gamma_dist.cdf(g, a)
        PM = s / np.sqrt(a) * (a * gamma_dist.cdf(g, a + 1.0) - a * F)
    m, mu = np.diff(F), np.diff(PM)
    up = np.clip((mu - x[:-1] * m) / h, 0.0, m)                  # the share of the cell's mass at its upper node
    p = np.zeros(n)
    p[:-1] += m - up
    p[1:] += up
    p[0] += F[0]
    return p


def censored_model(shares: dict, ks: dict, M, Vr, h: float = 2e-3, top: float = 25.0):
    """The latent series' daily constants, and the censored series' zero frequency and skewness, from the exact
    distribution of V = sum_j sqrt(w_j) U_j (independent standardized gamma components, skewness ks[j] >= 0;
    no simulation). V's probabilities below `top` are computed on a lattice of step h, each component by local
    moment matching (Gerber, 1982) and the sum by convolution; the components are bounded below, so only the
    part of each that can give V <= top is needed. With L_r(x) = E[V^r; V <= x] and the full moments E[V] = 0,
    E[V^2] = 1, E[V^3] = sum_j w_j^(3/2) k_j, the censored moments g_r(c) = E[max(c + V, 0)^r] are the full
    moments of c + V less their parts below zero (x = -c), e.g. g1(c) = c - c L_0 - L_1. On each calendar day,
    c solves g1^2 / g2 = M^2 / (M^2 + Var) (an increasing function of c) and sigma = M / g1(c), so the censored
    series has the day's mean M and variance Var. The zero frequency is the mean over days of P(V <= -c); the
    skewness of the standardized anomalies (a - M) / sqrt(Var), each of mean zero and variance one on every day,
    is the mean over days of their third moment. Returns (c, sigma, zero frequency, skewness)."""
    from scipy.signal import fftconvolve
    M, Vr = np.asarray(M, float), np.asarray(Vr, float)
    ratio = M * M / (M * M + Vr)
    m3 = sum(shares[p] ** 1.5 * ks[p] for p in PARTS if shares[p] > 0)
    if any(ks[p] < -1e-6 for p in PARTS if shares[p] > 0):
        raise ValueError("censored_model: a component with negative skewness (its lattice starts at the lower bound)")
    while True:
        comps = []
        for p in PARTS:
            w = shares[p]
            if w < 1e-10:
                continue
            s, k = np.sqrt(w), ks[p]
            # the lower bound -2 s / k, or 9 standard deviations down where that is lower (the probability
            # below is under 1e-18 for every skewness: a gamma's lower tail is lighter than the Gaussian's)
            comps.append((s, max(-2.0 * s / k, -9.0 * s) if k > 1e-6 else -9.0 * s, k))
        lb = sum(c[1] for c in comps)
        pmf, x0 = np.ones(1), 0.0
        for s, lo, k in comps:
            n = int(np.ceil((top - (lb - lo) - lo) / h)) + 2
            pmf = fftconvolve(pmf, _part_lattice(s, k, lo, n, h))
            x0 += lo
        x = x0 + h * np.arange(pmf.size)
        keep = x <= top
        x, pmf = x[keep], np.maximum(pmf[keep], 0.0)
        L = [np.cumsum(pmf * x ** r) for r in range(4)]
        c = np.r_[(-x)[::-1], -x[0] + np.geomspace(1e-3, 60.0, 400)]
        Lc = [np.r_[l[::-1], np.zeros(400)] for l in L]
        g1 = c - c * Lc[0] - Lc[1]
        g2 = c * c + 1.0 - (c * c * Lc[0] + 2 * c * Lc[1] + Lc[2])
        g3 = c ** 3 + 3 * c + m3 - (c ** 3 * Lc[0] + 3 * c * c * Lc[1] + 3 * c * Lc[2] + Lc[3])
        good = (g2 > 1e-14) & (g1 > 0)
        c, g1, g2, g3 = c[good], g1[good], g2[good], g3[good]
        hr = np.minimum(g1 * g1 / g2, 1.0)
        ok = np.r_[True, np.diff(hr) > 0]
        cd = np.interp(ratio, hr[ok], c[ok])
        if -cd.min() < top - 1.0:
            break
        if top >= 200.0:
            raise ValueError("censored_model: a daily constant lies beyond the lattice")
        top *= 2.0                                                 # a day mostly at zero: a longer lattice
    sig = M / np.interp(cd, c, g1)
    # the probability on a node spans the half cells on either side of it; none below V's lower bound x[0]
    zero = float(np.mean(np.interp(-cd, np.r_[x[0], x + h / 2], np.r_[0.0, L[0]], left=0.0)))
    # each day's skewness in units of sigma, where it does not depend on sigma: with A = max(c + V, 0),
    # E[A^r] = g_r(c), the third central moment over the variance^(3/2) (sigma^3 E3 - 3 M (M^2 + Var) + 2 M^3 in
    # flow units loses every digit on days that are mostly zero, where sigma is large)
    G1, G2, G3 = (np.interp(cd, c, gr) for gr in (g1, g2, g3))
    var = np.maximum(G2 - G1 * G1, 1e-300)
    return cd, sig, zero, float(np.mean((G3 - 3 * G1 * G2 + 2 * G1 ** 3) / var ** 1.5))


def role_gaussian(bt: "BasinType", n: int, rng) -> np.ndarray:
    """One unit-variance Gaussian series with the roles' dynamics (fit_dynamics): the sum of independent
    structures, each scaled by the square root of its share."""
    d = bt.dyn_shares
    g = np.sqrt(d["white"]) * rng.standard_normal(n)
    g = g + np.sqrt(d["smooth"]) * ar2_double(rng, n, bt.scales["smooth"])
    for p in ("fast", "slow"):
        g = g + np.sqrt(d[p]) * ar1(rng, n, bt.scales[p])
    return g


def _gaussian_parts(bt: "BasinType", n: int, rng) -> dict:
    """Each role's Gaussian series before the gamma transform (independent copies of the roles' dynamics; zero
    for a role the basin does not fill)."""
    return {p: (role_gaussian(bt, n, rng) if bt.shares[p] > 0 else np.zeros(n)) for p in PARTS}


def _transform_table(k, z_max=9.0, n=4001):
    """gamma_transform(., k) tabulated on a fine grid of the Gaussian value, for fast interpolation (the
    transform is monotone and smooth; the table's nodes are exact)."""
    z = np.linspace(-z_max, z_max, n)
    return z, gamma_transform(z, k)


def _skew_anom(a, X, V):
    """The skewness of the standardized anomalies of a record, computed as for the basin (basin_stats): the
    anomalies from a least-squares seasonal mean (design X), divided by the square root of a log-link
    seasonal variance (design V; Davidian and Carroll, 1987)."""
    b = np.linalg.lstsq(X, a, rcond=None)[0]
    anom = a - X @ b
    c = np.r_[np.log(max(np.mean(anom ** 2), 1e-12)), np.zeros(V.shape[1] - 1)]
    for _ in range(100):
        eta = V @ c
        mu = np.exp(eta)
        nc = np.linalg.lstsq(V, eta + (anom ** 2 - mu) / mu, rcond=None)[0]
        done = np.max(np.abs(nc - c)) < 1e-10
        c = nc
        if done:
            break
    std = anom / np.sqrt(np.exp(V @ c))
    std = std - std.mean()
    return float(np.mean(std ** 3) / np.mean(std ** 2) ** 1.5)


def shape_gmm(bt: "BasinType", M, Vr, h: float = 1e-3, records: int = 60, seed: int = 7, k_max: float = 60.0):
    """The scale lambda of the roles' skewnesses (k_r = lambda times the SAC-SMA component's, BasinType.skew) in a
    basin with zero flow, as a compromise between the basin's zero frequency and the skewness of its
    standardized anomalies: one parameter for two statistics, estimated by the
    generalized method of moments (Hansen, 1982) in its simulated form (McFadden, 1989). k minimizes
    J(k) = d(k)' W d(k), d the model's expected statistics less the basin's, W the inverse of the statistics'
    covariance over records of the basin's length (so each miss counts by the precision with which a record
    estimates that statistic). The expected zero frequency is exact (censored_model); the expected skewness is
    the mean over `records` simulated records of the basin's length, computed as for the basin (_skew_anom),
    with the same random numbers at every k (common random numbers), so J is smooth in k. W is estimated from
    the same records at the k that minimizes the zero frequency's miss alone (a first-step estimate). J is
    Hansen's statistic for the compromise: below 3.84 (chi-square, one degree of freedom, 5%), both statistics
    are within the sampling error of a record. Returns (k, record)."""
    from scipy.optimize import minimize_scalar
    from model_selection.preprocessing.seasonal import calendar_day
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1980-10-01", periods=bt.days, freq="D")
    d = calendar_day(dates)
    X = seasonal_design(d, len(bt.mean_coefs))
    V = seasonal_design(d, len(bt.logvar_coefs))
    gauss = [_gaussian_parts(bt, bt.days, rng) for _ in range(records)]
    target = np.array([bt.zero_share, bt.skew_anom])
    ratio = {p: bt.role_ratio(p) for p in PARTS}
    live = [p for p in PARTS if bt.shares[p] > 0]
    ks_of = lambda lam: {p: lam * ratio[p] for p in PARTS}

    def per_record(lam):
        ks = ks_of(lam)
        cd, sig, zero, _ = censored_model(bt.shares, ks, M, Vr, h)
        tabs = {p: _transform_table(ks[p]) for p in live}
        zs, sk = [], []
        for gp in gauss:
            U = sum(np.sqrt(bt.shares[p]) * np.interp(gp[p], *tabs[p]) for p in live)
            a = np.maximum(sig[d] * (cd[d] + U), 0.0)
            zs.append(np.mean(a <= 0))
            sk.append(_skew_anom(a, X, V))
        return zero, np.array(zs), np.array(sk)

    lam_max = k_max / max(abs(ratio[p]) for p in live)       # no role's skewness beyond k_max
    grid = np.r_[0.0, np.geomspace(0.05 * lam_max / k_max, lam_max, 25)]
    zero_miss = [abs(censored_model(bt.shares, ks_of(k), M, Vr, h)[2] - bt.zero_share) for k in grid]
    k0 = float(grid[int(np.argmin(zero_miss))])
    _, zs0, sk0 = per_record(k0)
    W = np.linalg.inv(np.cov(np.vstack([zs0, sk0])) + 1e-12 * np.eye(2))
    cache = {}

    def J(k):
        k = float(min(max(k, 0.0), lam_max))
        if k not in cache:
            zero, _, sk = per_record(k)
            dv = np.array([zero, sk.mean()]) - target
            cache[k] = float(dv @ W @ dv)
        return cache[k]
    vals = np.array([J(k) for k in grid])
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    k = float(minimize_scalar(J, bounds=(lo, hi), method="bounded", options={"xatol": 1e-3}).x) if hi > lo else lo
    if J(k) > vals[i]:
        k = float(grid[i])
    zero, zs, sk = per_record(k)
    return k, {"J": J(k), "zero_share": zero, "skew": float(sk.mean()), "zero_sd": float(zs.std(ddof=1)),
               "skew_sd": float(sk.std(ddof=1)), "records": records}


def fit_censored(bt: "BasinType", years: int = 400, iters: int = 4, seed: int = 2026, h: float = 1e-3,
                 h_final: float = 2.5e-4):
    """A basin whose synthetic truth is sometimes zero: the synthetic truth is a latent series censored at zero,
    a = max(mu(d) + sigma(d) V, 0), V the sum of the components (Tobin, 1958; for daily precipitation, Bardossy
    and Plate, 1992; Kleiber et al., 2012). The latent series is fitted so that the censored series reproduces
    the basin's statistics, which are those of the synthetic truth with its zeros:
    - each calendar day's mean and variance, exactly (censored_model);
    - the zero frequency and the skewness of the standardized anomalies, through the scale lambda of the
      roles' skewnesses (their ratios SAC-SMA's components'), one parameter for two statistics: the compromise of the generalized method of moments, each
      miss weighted by the precision of the statistic over a record of the basin's length (shape_gmm);
    - the autocorrelation of the standardized anomalies at lags 1 to 3 years: censoring changes it, so the
      components are fitted to a latent target that is corrected, by simulation, until the censored series'
      autocorrelation matches the basin's (method of simulated moments; McFadden, 1989).
    The simulated autocorrelation carries Monte Carlo error, so the iterations stop when its misfit is within half
    the sampling error of the basin's own estimate. The iteration kept is the one with the smallest autocorrelation
    misfit among those whose shape compromise is within the records' sampling error (Hansen's J below 3.84), or
    the one with the smallest J if none is. Its daily constants are recomputed on a finer lattice (h_final).
    Returns the fit record."""
    from validation.synthetic.basin_stats import LAGS
    from model_selection.preprocessing.seasonal import calendar_day
    rng = np.random.default_rng(seed)
    M, Vr = _calendar_targets(bt)
    r_target = np.asarray(bt.target["acf_std"])
    lags = np.arange(1, len(r_target) + 1)
    r_lat = r_target.copy()
    history = []
    for it in range(iters):
        k, gm = shape_gmm(bt, M, Vr, h)
        bt.k_scale = k
        cd, sig, zero, _ = censored_model(bt.shares, bt.skews(), M, Vr, h)
        # simulate the censored series and its standardized anomalies' autocorrelation
        bt.m_day, bt.s_day = cd * sig, sig
        dates = pd.date_range("2001-01-01", periods=int(years * 365.25), freq="D")
        d = calendar_day(dates)
        a = np.maximum(bt.m_day[d] + bt.s_day[d] * sum(parts(bt, len(dates), rng).values()), 0.0)
        z = (a - M[d]) / np.sqrt(Vr[d])
        zc = z - z.mean()
        f = np.fft.rfft(zc, 2 * len(zc))
        ac = np.fft.irfft(f * np.conj(f))[: len(lags) + 1]
        r_cens = ac[1:] / ac[0]
        rms = float(np.sqrt(np.mean((r_cens - r_target) ** 2)))
        history.append({"iteration": it, "k_scale": k, "zero_share_sim": float(np.mean(a <= 0)), "acf_rms": rms,
                        **{f"gmm_{key}": v for key, v in gm.items()},
                        "dyn_shares": dict(bt.dyn_shares), "scales": dict(bt.scales)})
        se = float(np.mean(bartlett_se(r_target, len(r_target), bt.days)))
        if rms < 0.5 * se or it == iters - 1:
            break
        r_lat = np.clip(r_lat + (r_target - r_cens), 0.0, 0.999)
        fit_dynamics(bt, r_lat)
    ok = [x for x in history if x["gmm_J"] < 3.84]
    best = min(ok, key=lambda x: x["acf_rms"]) if ok else min(history, key=lambda x: x["gmm_J"])
    k, bt.dyn_shares, bt.scales = best["k_scale"], dict(best["dyn_shares"]), dict(best["scales"])
    bt.k_scale = k
    cd, sig, zero, _ = censored_model(bt.shares, bt.skews(), M, Vr, h_final)
    bt.m_day, bt.s_day = cd * sig, sig
    rec = {"k_scale": k, "skews": bt.skews(), "m_day": bt.m_day.tolist(), "s_day": bt.s_day.tolist(), "dyn_shares": bt.dyn_shares,
           "scales": bt.scales, "history": history, "kept_iteration": best["iteration"], "gmm_J": best["gmm_J"],
           "skew_target": bt.skew_anom, "skew": best["gmm_skew"], "skew_sd": best["gmm_skew_sd"],
           "zero_share_target": bt.zero_share, "zero_share": zero, "zero_sd": best["gmm_zero_sd"]}
    bt.censored_fit = rec
    return rec


def bartlett_se(rho, n_lags, n=None):
    """Standard error of the sample autocorrelation at lags 1..n_lags (Bartlett, 1946), from an
    autocorrelation rho at lags 1..len(rho) (zero beyond), for a record of n values (only relative
    sizes matter for the weights, so n defaults to 1)."""
    rho = np.asarray(rho, dtype=float)
    M = len(rho)
    full = np.r_[rho[::-1], 1.0, rho]                 # lags -M..M
    def at(i):
        i = np.abs(i)
        return np.where(i <= M, np.r_[1.0, rho][np.minimum(i, M)], 0.0)
    m = np.arange(-M, M + 1)
    out = np.empty(n_lags)
    for h in range(1, n_lags + 1):
        rh = at(np.array(h))
        v = full ** 2 + at(m + h) * at(m - h) - 4 * rh * full * at(m - h) + 2 * rh ** 2 * full ** 2
        out[h - 1] = np.sqrt(max(v.sum(), 1e-12) / (n or 1))
    return out


def _canonical(f: str) -> bytes:
    """A file's content in a canonical form: JSON loaded and dumped with sorted keys, CSV read as rows of stripped
    cells. Independent of line endings, whitespace and key order, so the same data gives the same bytes on every
    machine and checkout."""
    import csv
    if f.endswith(".json"):
        with open(f) as fh:
            return json.dumps(json.load(fh), sort_keys=True, separators=(",", ":")).encode()
    with open(f, newline="") as fh:
        return "\n".join(",".join(c.strip() for c in row) for row in csv.reader(fh) if row).encode()


def data_stamp(path: str = DATA) -> str:
    """The SHA-256 of the statistics and the component shares, in canonical form (_canonical): the fitted parts'
    cache is valid for this content. A hash of the content, not of the files' bytes or modification times, so the
    cache holds across copies, checkouts and platforms."""
    import hashlib
    h = hashlib.sha256()
    for f in (path, ROLE_SHARES):
        h.update(_canonical(f))
        h.update(b"\0")
    return h.hexdigest()


def record_stamp(path: str = DATA) -> str:
    """One-off migration of fitted_parts.json to the content stamp, without refitting (python -m
    validation.synthetic.generator --stamp): done only if the committed parts match these files under the earlier
    stamp (their raw bytes on this machine, or those bytes with CRLF as LF). Returns what it did."""
    import hashlib
    cache = os.path.join(os.path.dirname(path), "fitted_parts.json")
    with open(cache) as fh:
        saved = json.load(fh)
    new = data_stamp(path)
    if saved.get("stamp") == new:
        return "already in the new form"
    earlier = []
    for norm in (lambda b: b, lambda b: b.replace(b"\r\n", b"\n")):
        h = hashlib.sha256()
        for f in (path, ROLE_SHARES):
            with open(f, "rb") as fh:
                h.update(norm(fh.read()))
        earlier.append(h.hexdigest())
    if saved.get("stamp") not in earlier:
        return "fitted_parts.json does not match these files: not restamped (refit with --refit)"
    saved["stamp"] = new
    with open(cache, "w") as fh:
        json.dump(saved, fh, indent=1)
    return "restamped"


def load_types(path: str = DATA, fit: bool = True) -> dict[str, BasinType]:
    with open(path) as fh:
        raw = json.load(fh)
    out = {}
    for g, r in raw.items():
        out[g] = BasinType(gauge=g, group=r["group"], days=int(r["days"]),
                           mean_coefs=np.asarray(r["mean_coefs"]), logvar_coefs=np.asarray(r["logvar_coefs"]),
                           shares={p: float(r[f"w_{p}"]) for p in PARTS},     # replaced by the roles below
                           scales={p: float(r[f"scale_{p}"]) for p in PARTS[:3]},
                           skew_anom=float(r["skew_anom"]), zero_share=float(r["zero_share"]),
                           obs_log_sd=float(r["obs_log_sd"]), obs_log_lag1=float(r["obs_log_lag1"]), target=r)
        bt = out[g]
        bt.dyn_shares = dict(bt.shares)               # the nested fit of basin_stats: the dynamics' starting point
        bt.roles = component_roles(g)
        bt.comp_skew = component_skews(g)
        out[g] = assign_roles(bt, next(c for c in COMPONENTS if c in bt.roles))   # default roles
    if fit:
        # The fitted parts are a committed input (fitted_parts.json, next to the statistics): loading never refits.
        # If they do not belong to these statistics, loading stops; refitting is explicit (refit_parts, --refit).
        cache = os.path.join(os.path.dirname(path), "fitted_parts.json")
        if not os.path.exists(cache):
            raise RuntimeError(f"{cache} not found: run python -m validation.synthetic.generator --refit")
        with open(cache) as fh:
            saved = json.load(fh)
        if saved.get("stamp") != data_stamp(path) or saved.get("version") != FIT_VERSION:
            raise RuntimeError(f"{cache} does not belong to the current statistics or fit version: run python -m "
                               "validation.synthetic.generator --refit, and commit the result")
        for g, bt in out.items():
            bt.dyn_shares, bt.scales, bt.acf_rms = saved[g]["dyn_shares"], saved[g]["scales"], saved[g]["acf_rms"]
            c = saved[g].get("censored")
            if c is not None:
                bt.dyn_shares, bt.scales, bt.k_scale = c["dyn_shares"], c["scales"], c["k_scale"]
                bt.m_day, bt.s_day, bt.censored_fit = np.asarray(c["m_day"]), np.asarray(c["s_day"]), c
    return out


def refit_parts(path: str = DATA) -> str:
    """Fit every basin's dynamics (and censored fit) to the statistics and write fitted_parts.json: the only way the
    fitted parts change. Commit the result."""
    out = load_types(path, fit=False)
    saved = {"stamp": data_stamp(path), "version": FIT_VERSION}
    for g, bt in out.items():
        fit_dynamics(bt)                       # lambda from the basin's skewness (a start if censored)
        rec = dict(dyn_shares=bt.dyn_shares, scales=bt.scales, acf_rms=bt.acf_rms)
        if bt.zero_share > 0:
            rec["censored"] = fit_censored(bt)
        saved[g] = rec
    cache = os.path.join(os.path.dirname(path), "fitted_parts.json")
    with open(cache, "w") as fh:
        json.dump(saved, fh, indent=1)
    return cache


def seasonal_design(days: np.ndarray, n_coefs: int) -> np.ndarray:
    from model_selection.preprocessing.seasonal import harmonics
    K = (n_coefs - 1) // 2
    return np.column_stack([np.ones(len(days)), harmonics(days, 1, K)])


def ar1(rng, n, scale):
    """Stationary Gaussian AR(1) of unit variance, coefficient exp(-1/scale)."""
    phi = float(np.exp(-1.0 / scale))
    e = rng.standard_normal(n) * np.sqrt(1.0 - phi * phi)
    e[0] = rng.standard_normal()
    return lfilter([1.0], [1.0, -phi], e)


def ar2_double(rng, n, scale):
    """Stationary Gaussian AR(2) of unit variance with a double root p = exp(-1/scale):
    x_t = 2p x_{t-1} - p^2 x_{t-2} + e_t; autocorrelation p^h (1 + h (1 - p^2) / (1 + p^2)). Started from
    its stationary distribution of (x_0, x_1)."""
    p = float(np.exp(-1.0 / scale))
    f1, f2 = 2 * p, -p * p
    r1 = f1 / (1 - f2)
    var_e = (1 + f2) * ((1 - f2) ** 2 - f1 ** 2) / (1 - f2)      # innovation variance for unit variance
    x = np.empty(n)
    z = rng.standard_normal(2)
    x[0] = z[0]
    x[1] = r1 * z[0] + np.sqrt(1 - r1 * r1) * z[1]
    e = rng.standard_normal(n) * np.sqrt(var_e)
    # lfilter with initial conditions reproducing x[0], x[1]
    zi = np.array([f1 * x[1] + f2 * x[0], f2 * x[1]])
    x[2:] = lfilter([1.0], [1.0, -f1, -f2], e[2:], zi=zi)[0]
    return x


def gamma_transform(x, k):
    """A standard Gaussian series to a standardized Pearson type III marginal (mean 0, variance 1, skewness
    k), preserving rank (a monotone transform of each value). For k > 0 a standardized gamma variable; for
    k < 0 its mirror image, -(gamma of skewness -k), the same family with the long tail below (Pearson type
    III takes either sign of skewness)."""
    if k < -1e-6:
        return -gamma_transform(-np.asarray(x), -k)
    if abs(k) <= 1e-6:
        return x
    shape = 4.0 / (k * k)
    u = np.clip(norm.cdf(x), 1e-15, 1 - 1e-15)
    return (gamma_dist.ppf(u, shape) - shape) / np.sqrt(shape)



def pearson3_draws(rng, size, k):
    """Independent standardized gamma draws of skewness k (the marginal of gamma_transform; Gaussian at k = 0),
    drawn directly: faster than the transform for large independent samples."""
    if abs(k) <= 1e-6:
        return rng.standard_normal(size)
    a = 4.0 / (k * k)
    u = (rng.gamma(a, 1.0, size) - a) / np.sqrt(a)
    return u if k > 0 else -u

def parts(bt: BasinType, n: int, rng) -> dict[str, np.ndarray]:
    """The roles' series sqrt(w_r) U_r (U_r standardized, skewness BasinType.skew(r)), independent of each other:
    each the gamma transform of its own copy of the roles' Gaussian dynamics; zero for a role the basin does not
    fill."""
    return {p: (np.sqrt(bt.shares[p]) * gamma_transform(role_gaussian(bt, n, rng), bt.skew(p)) if bt.shares[p] > 0
                else np.zeros(n)) for p in PARTS}


def seasonal(bt: BasinType, dates: pd.DatetimeIndex):
    """The seasonal mean and spread of the series before censoring on each date: the latent series' own
    (fit_censored) in a basin with zero flow, otherwise the basin's fitted cycles."""
    from model_selection.preprocessing.seasonal import calendar_day
    d = calendar_day(dates)
    if bt.m_day is not None:
        return bt.m_day[d], bt.s_day[d]
    m = seasonal_design(d, len(bt.mean_coefs)) @ bt.mean_coefs
    s = np.exp(0.5 * seasonal_design(d, len(bt.logvar_coefs)) @ bt.logvar_coefs)
    return m, s


def seasonal_targets(bt: BasinType, dates: pd.DatetimeIndex):
    """The basin's own seasonal mean and spread of the synthetic truth on each date (its fitted cycles, zeros
    included). The same as seasonal() in a perennial basin; in an intermittent one, seasonal() gives the latent
    series' shift and scale instead. The multiplicative construction, which has no latent series, uses these."""
    from model_selection.preprocessing.seasonal import calendar_day
    d = calendar_day(dates)
    m = seasonal_design(d, len(bt.mean_coefs)) @ bt.mean_coefs
    s = np.exp(0.5 * seasonal_design(d, len(bt.logvar_coefs)) @ bt.logvar_coefs)
    return m, s


def basin_loss(bt: BasinType, rng=None, years: int = 1000) -> float:
    """L: the quantile of a* at the zero-flow share, from a long simulation (0 in perennial basins). A basin
    fitted under censoring (fit_censored) has its zero share built into the latent series: L = 0."""
    if bt.zero_share <= 0 or bt.m_day is not None:
        return 0.0
    rng = rng or np.random.default_rng(12345)
    dates = pd.date_range("2001-01-01", periods=int(years * 365.25), freq="D")
    m, s = seasonal(bt, dates)
    a = m + s * sum(parts(bt, len(dates), rng).values())
    return float(np.quantile(a, bt.zero_share))


def generate(bt: BasinType, dates: pd.DatetimeIndex, rng, loss: float | None = None) -> pd.DataFrame:
    """One realization of the basin type on dates: the seasonal mean m and scale s, the scaled
    components (s * U_j), a* and the true flow a on the analysis scale, the observation error w and the
    observed o on the analysis scale."""
    n = len(dates)
    m, s = seasonal(bt, dates)
    U = parts(bt, n, rng)
    L = basin_loss(bt) if loss is None else loss
    a_star = m + s * sum(U.values())
    a = np.maximum(a_star - L, 0.0)
    sd = bt.obs_log_sd / 2.0                       # the analysis scale is the square root of flow
    w = np.exp(sd * ar1(rng, n, -1.0 / np.log(bt.obs_log_lag1)) - sd * sd / 2.0)
    out = {"m": m, "s": s, **{f"c_{p}": s * U[p] for p in PARTS}, "a_star": a_star, "a": a, "w": w, "o": a * w}
    return pd.DataFrame(out, index=dates).assign(loss=L)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="The fitted parts of the synthetic generator (fitted_parts.json).")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--refit", action="store_true", help="refit every basin's parts and write fitted_parts.json")
    g.add_argument("--stamp", action="store_true", help="one-off: record the content stamp for the committed parts")
    a = ap.parse_args()
    print(f"wrote {refit_parts()}" if a.refit else record_stamp())

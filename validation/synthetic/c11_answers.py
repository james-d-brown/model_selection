"""Known answers for C11's errors of omission on the fully synthetic structures (docs/methods.md, G.6 C11 and
G.5.3, Known answers and Structures for the search).

The known answer is the minimal set, each of whose members adds at least the acceptance floor given the others.
It is fixed by the construction alone: which formulations carry which component (validation.synthetic.
fs_structures), and each member's exact contribution given the other members and the time of year, on each tier's
scale, from the construction's distributions. Nothing here comes from the selection method: no selection rule,
test, regressor, censoring device or estimator. This module imports nothing from model_selection, and its seasonal
cycles are computed here from the generator's coefficients (the harmonics' convention reproduced, not imported).

The construction on calendar day d, on the analysis scale (validation.synthetic.generator, fs_structures):
  x_j = s(d) sqrt(w_j) U_j, U_j independent standardized Pearson type III with skewness k_j (j: fast, inter, base),
  T = max(m(d) + sum_j x_j - L, 0), O = T w, w = exp(sd A - sd^2 / 2), sd = sigma_O / 2, so E w = 1 and
  E w^2 = exp(sigma_O^2 / 4),
  S_j = max(m(d) + x_j + e_j - L, 0), e_j the sum of independent copies of the other components.

Implemented so far: perennial basins where the floor at zero can never bind (the components' lower bounds, -2/k_j
standard deviations, sum to more than -m/s on every day), where T = m + sum_j x_j and S_j = m + x_j + e_j exactly.
The specialists are then independent of each other, and each has the distribution of T.

Base set (the three specialists), each specialist given the other two and the time of year:
- Linear: the squared partial correlation from the within-day covariances averaged over the days (cases.
  linear_answer's definition). Within a day, Cov(O, S_j) = s^2 w_j, Cov(S_j, S_k) = 0, Var S_j = s^2 and
  Var O = E[w^2] (m^2 + s^2) - m^2. Closed form.
- Nonlinear: the share of the variation of O left by E[O | S_-j, d] that E[O | S, d] explains, pooled over the
  days. E[O | S, d] = m + sum_k mu_k(S_k), with mu_k(y) = E[x_k | S_k = y], so the numerator is E[mu_j(S_j)^2] and
  the denominator Var O - sum_{k != j} E[mu_k(S_k)^2]. Since everything scales with s(d), E[mu_j(S_j)^2] =
  s(d)^2 A_j, with A_j = E[E[X_j | X_j + E_j]^2] for the standardized X_j = sqrt(w_j) U_j and E_j its copies' sum.

A_j is computed on a lattice of cells of width h in standardized units: each component's cells carry their exact
probability and first moment (the gamma's partial expectations), so unbounded densities (shape below one) are
exact cell by cell. The conditional mean is taken given the sum of the cell indices, a coarsening of X_j + E_j
that converges to it as h falls; the tolerance is set by halving h (refinement), and checked against the exact
Gaussian result A_j = w_j^2 and the bounds w_j^2 <= A_j <= w_j.
"""
from __future__ import annotations

import os

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import gamma as gamma_dist, norm

COMPONENTS = ("fast", "inter", "base")
N_DAYS = 365
TAIL = 1e-14                      # probability left out of each component's upper tail


# ------------------------------------------------------------------ the construction's parameters

def _harmonics(days, k_to):
    """sin and cos of 2 pi k d / 365 for k = 1..k_to, in pairs (the convention the generator's seasonal design
    uses; reproduced here, not imported)."""
    a = 2.0 * np.pi * np.asarray(days, float)[:, None] * np.arange(1, k_to + 1)[None, :] / N_DAYS
    return np.stack([np.sin(a), np.cos(a)], axis=2).reshape(len(days), -1)


def seasonal_cycles(bt):
    """(m, s) on calendar days 0..364: the latent series' own shift and scale where the basin is fitted under
    censoring, otherwise the cycles of the mean and the spread from the generator's coefficients."""
    if bt.m_day is not None:
        return np.asarray(bt.m_day, float), np.asarray(bt.s_day, float)
    d = np.arange(N_DAYS)
    design = lambda n: np.column_stack([np.ones(N_DAYS), _harmonics(d, (n - 1) // 2)])
    m = design(len(bt.mean_coefs)) @ bt.mean_coefs
    s = np.exp(0.5 * design(len(bt.logvar_coefs)) @ bt.logvar_coefs)
    return m, s


def basin(gauge, types=None):
    """The FS construction's parameters for one basin: each component's share of the variance and skewness (the
    roles fs_structures assigns), the seasonal cycles, the loss and the measurement error's log sd."""
    from validation.synthetic import generator as G
    bt0 = (types or G.load_types())[gauge]
    bt = G.assign_roles(bt0, next(c for c in COMPONENTS if c in bt0.roles))
    role_of = {c: r for r, c in bt.role_comp.items() if c is not None}
    m, s = seasonal_cycles(bt)
    return {"gauge": gauge, "shares": {c: float(bt.roles[c]) for c in role_of},
            "skews": {c: float(bt.skew(role_of[c])) for c in role_of}, "m": m, "s": s,
            "loss": float(G.basin_loss(bt)) if bt.zero_share > 0 and bt.m_day is None else 0.0,
            "obs_sd": float(bt.obs_log_sd), "zero_share": float(bt.zero_share)}


def floor_can_bind(par) -> bool:
    """True when m + sum_j x_j can fall below the loss on some day: the components' lower bounds (-2/k_j standard
    deviations for k_j > 0, unbounded otherwise) summed, against (m - L)/s."""
    lb = 0.0
    for c, w in par["shares"].items():
        k = par["skews"][c]
        if k <= 1e-6:
            return True
        lb += np.sqrt(w) * (-2.0 / k)
    return bool(np.min((par["m"] - par["loss"]) / par["s"]) + lb < 0)


# ------------------------------------------------------------------ lattice distributions

def cells(k: float, scale: float, h: float):
    """(origin, p, m1): the standardized Pearson III component scale * U, skewness k, on cells
    [origin + i h, origin + (i + 1) h), i = 0, 1, ...: each cell's probability p and first moment m1 = E[X; cell],
    exactly (the gamma's partial expectations; the normal's for k = 0). For k > 0 the origin is the lower bound,
    -2/k standard deviations, so that a density that is unbounded there (shape below one) always starts a cell.
    The upper tail beyond the 1 - TAIL quantile is dropped (and the lower one for k = 0)."""
    if abs(k) <= 1e-6:
        lo, hi = norm.ppf(TAIL) * scale, norm.isf(TAIL) * scale
        n = int(np.ceil((hi - lo) / h))
        e = (lo + np.arange(n + 1) * h) / scale
        upper = e > 0
        p = _cell_diff(norm.cdf(e), norm.sf(e), upper)
        M = -norm.pdf(e)                                   # E[U; U < e] = -phi(e)
        return lo, p, scale * np.diff(M)
    if k < 0:
        raise NotImplementedError("negative skewness")
    a = 4.0 / (k * k)                                      # U = (G - a) / sqrt(a), G ~ Gamma(a)
    lo = -np.sqrt(a) * scale                               # the lower bound, -2/k standard deviations
    hi = (gamma_dist.isf(TAIL, a) - a) / np.sqrt(a) * scale
    n = int(np.ceil((hi - lo) / h))
    e = lo + np.arange(n + 1) * h                          # cell edges in X units
    g = np.clip(e / scale * np.sqrt(a) + a, 0.0, None)     # in G units
    # E[G; G < g] = a F_{a+1}(g). Differences are taken of the distribution function below the median and of the
    # survival function above it, so that cells in either tail keep their precision.
    upper = g > gamma_dist.median(a)
    p = _cell_diff(gamma_dist.cdf(g, a), gamma_dist.sf(g, a), upper)
    mg = a * _cell_diff(gamma_dist.cdf(g, a + 1), gamma_dist.sf(g, a + 1), upper)   # E[G; cell]
    m1 = scale * (mg - a * p) / np.sqrt(a)
    return lo, p, m1


def _cell_diff(F, S, upper):
    """Each cell's probability between consecutive edges: F(b) - F(a) where the cell's lower edge is below the
    median, S(a) - S(b) where it is above."""
    lo_upper = upper[:-1]
    return np.where(lo_upper, S[:-1] - S[1:], F[1:] - F[:-1])


def _conv(a, b):
    """(origin, p) of the sum: the convolution of two lattice distributions with the same cell width (the origins
    add, so each component keeps its own alignment)."""
    return a[0] + b[0], np.clip(fftconvolve(a[1], b[1]), 0.0, None)


def posterior_second_moment(par, j: str, h: float) -> float:
    """A_j = E[E[X_j | X_j + E_j]^2] in standardized units (module docstring), with the conditional mean given the
    sum of the cell indices."""
    w, k = par["shares"], par["skews"]
    lat = {c: cells(k[c], np.sqrt(w[c]), h) for c in w}
    others = [c for c in w if c != j]
    E = lat[others[0]][:2]
    for c in others[1:]:
        E = _conv(E, lat[c][:2])
    i0, p, m1 = lat[j]
    py = np.clip(fftconvolve(p, E[1]), 0.0, None)
    num = fftconvolve(m1, E[1])
    keep = py > 1e-300
    return float(np.sum(num[keep] ** 2 / py[keep]))


def posterior_second_moments(par, h: float) -> dict:
    return {c: posterior_second_moment(par, c, h) for c in par["shares"]}


# ------------------------------------------------------------------ the base set's contributions

def _var_obs(par):
    """Var O on each day: E[w^2] (m^2 + s^2) - m^2, with T = m + sum_j x_j."""
    v = np.exp(par["obs_sd"] ** 2 / 4.0)
    return v * (par["m"] ** 2 + par["s"] ** 2) - par["m"] ** 2


def linear_base(par) -> dict:
    """{member: the squared partial correlation of O and S_j given the other specialists and the time of year},
    from the within-day covariance matrix averaged over the days (O, S_fast, S_inter, S_base)."""
    _require_no_floor(par)
    comps = list(par["shares"])
    s2 = par["s"] ** 2
    n = len(comps) + 1
    cov = np.zeros((n, n))
    cov[0, 0] = np.mean(_var_obs(par))
    for a, c in enumerate(comps, start=1):
        cov[0, a] = cov[a, 0] = np.mean(s2) * par["shares"][c]
        cov[a, a] = np.mean(s2)
    out = {}
    for a, c in enumerate(comps, start=1):
        out[c] = _partial_r2(cov, 0, a, [b for b in range(1, n) if b != a])
    return out


def nonlinear_base(par, h: float = 0.01, A: dict | None = None) -> dict:
    """{member: the share of the variation of O left by E[O | S_-j, d] that E[O | S, d] explains, pooled over the
    days}."""
    _require_no_floor(par)
    A = A or posterior_second_moments(par, h)
    s2, vo = par["s"] ** 2, _var_obs(par)
    out = {}
    for c in par["shares"]:
        rest = sum(A[k] for k in A if k != c)
        out[c] = float(np.sum(s2 * A[c]) / np.sum(vo - s2 * rest))
    return out


def _partial_r2(cov, i, j, given):
    """The squared partial correlation of variables i and j given `given`, from a covariance matrix."""
    idx = [i, j] + list(given)
    S = cov[np.ix_(idx, idx)]
    P = np.linalg.inv(S)
    return float(P[0, 1] ** 2 / (P[0, 0] * P[1, 1]))


def _require_no_floor(par):
    if floor_can_bind(par):
        raise NotImplementedError(f"{par['gauge']}: the floor at zero can bind; the floored construction is not "
                                  "implemented yet")


def refine(fn, h0: float = 0.04, levels: int = 4) -> list:
    """[(h, value)] for h0, h0 / 2, ...: the refinement that sets a lattice answer's tolerance."""
    return [(h0 / 2 ** i, fn(h0 / 2 ** i)) for i in range(levels)]


def converge(fn, h0: float = 0.02, levels: int = 5) -> dict:
    """A lattice answer with its tolerance: values at h0, h0 / 2, ..., and Aitken's extrapolation from the last
    three, valid when the differences shrink geometrically in one direction (checked: the ratio of the last two
    differences must lie in (0, 0.75)). The tolerance is the distance from the finest value to the extrapolation,
    doubled; the answer is the extrapolation."""
    seq = refine(fn, h0, levels)
    v = np.array([x for _, x in seq])
    d1, d2 = v[-2] - v[-3], v[-1] - v[-2]
    if d1 == 0 or d2 == 0:
        return {"value": float(v[-1]), "tolerance": 0.0, "ratio": 0.0, "sequence": seq}
    r = d2 / d1
    if not 0 < r < 0.75:
        raise ArithmeticError(f"the refinement does not converge geometrically: ratio {r:.3f}, values {v}")
    limit = v[-1] + d2 * r / (1 - r)
    return {"value": float(limit), "tolerance": float(2 * abs(limit - v[-1])), "ratio": float(r), "sequence": seq}


# ------------------------------------------------------------------ the composite B = sqrt(mean of S_k^2)
#
# B's moments use the identity, for X >= 0 (Schurger, 2002, the case 0 < r < 1, here r = 1/2):
#     E[sqrt(X)] = 1 / (2 sqrt(pi)) * int_0^inf (1 - E[exp(-t X)]) t^(-3/2) dt,
# and, as a second form (Cressie and Borkent, 1986, with r = 1/2),
#     E[sqrt(X)] = 1 / sqrt(pi) * int_0^inf u^(-1/2) E[X exp(-u X)] du.
# With X = (S_s^2 + S_i^2 + S_b^2) / 3 and the specialists independent on each day, E[exp(-t X)] is the product of
# the three single-specialist transforms, and E[sqrt(X) g(S_j)] (g(s) = s, or mu_j(s)) splits in the same way. Every
# moment is then a one-dimensional integral over t of products of one-dimensional lattice expectations. In units of
# s(d), S_k = s (rho + Y_k), rho = m / s, and Y_k has the distribution of the sum of all three standardized
# components (its own and two independent copies), the same for every k.

def sum_lattice(par, h: float):
    """The standardized sum Y = sum_j X_j on the lattice: (cell probabilities p_Y, the cell means E[Y | cell], and
    {j: E[X_j | cell]}, the posterior means mu_j of each specialist's own component, in units of s)."""
    w, k = par["shares"], par["skews"]
    lat = {c: cells(k[c], np.sqrt(w[c]), h) for c in w}
    comps = list(w)
    p_all = lat[comps[0]][1]
    for c in comps[1:]:
        p_all = fftconvolve(p_all, lat[c][1])
    p_all = np.clip(p_all, 0.0, None)
    keep = p_all > 1e-300
    mu = {}
    for c in comps:
        rest = None
        for o in comps:
            if o != c:
                rest = lat[o][1] if rest is None else fftconvolve(rest, lat[o][1])
        num = fftconvolve(lat[c][2], np.clip(rest, 0.0, None))
        mu[c] = np.where(keep, num / np.where(keep, p_all, 1.0), 0.0)
    y = sum(mu.values())                                    # E[Y | cell] = sum_j E[X_j | cell]
    # normalized to the retained cells: the dropped tail (below 3 TAIL) would otherwise enter 1 - E[exp(-t X)] as a
    # constant, which the Laplace identity's t^(-3/2) weight amplifies at small t
    pk = p_all[keep] / p_all[keep].sum()
    return pk, y[keep], {c: v[keep] for c, v in mu.items()}


def _log_t_grid(step: float = 0.1, lo: float = -45.0, hi: float = 45.0):
    v = np.arange(lo, hi + step / 2, step)
    return np.exp(v), step


def b_moments_std(rho: float, p, y, mu: dict, step: float = 0.1, form: str = "laplace") -> dict:
    """In units of s, for one value of rho: E[B'], E[B' (rho + Y_j)] and E[B' mu_j(Y_j)] for each j, with
    B' = sqrt(sum_k (rho + Y_k)^2 / 3) and Y_1, Y_2, Y_3 independent copies of the lattice Y. form: "laplace"
    (the first identity) or "derivative" (the second)."""
    t, dv = _log_t_grid(step)
    q = (rho + y) ** 2 / 3.0                                # each specialist's share of X
    E = np.exp(-np.outer(t, q))                             # (t, cells)
    L = E @ p                                               # E[exp(-t q)] for one specialist
    out = {}
    if form == "laplace":
        # integrand in v = log t: (1 - ...) t^(-1/2), times dv. With D = 1 - L = E[1 - exp(-t q)] computed by expm1
        # (no cancellation at small t): 1 - L^3 = D (3 - 3 D + D^2), and
        # E[g] - E[g exp(-t q)] L^2 = E[g (1 - exp(-t q))] + E[g exp(-t q)] D (2 - D).
        one_minus = -np.expm1(-np.outer(t, q))
        D = one_minus @ p
        out["B"] = np.sum(D * (3 - 3 * D + D * D) * t ** -0.5) * dv / (2 * np.sqrt(np.pi))
        for c, g in [("S", rho + y)] + [(f"mu_{j}", m) for j, m in mu.items()]:
            val = one_minus @ (g * p) + (E @ (g * p)) * D * (2 - D)
            out[c] = np.sum(val * t ** -0.5) * dv / (2 * np.sqrt(np.pi))
    elif form == "derivative":
        # E[X h exp(-u X)] in v = log u: u^(1/2) times dv
        Lq = E @ (q * p)                                    # E[q exp(-u q)]
        out["B"] = np.sum(3 * Lq * L ** 2 * t ** 0.5) * dv / np.sqrt(np.pi)
        for c, g in [("S", rho + y)] + [(f"mu_{j}", m) for j, m in mu.items()]:
            Egt, Egqt = E @ (g * p), E @ (g * q * p)
            val = Egqt * L ** 2 + 2 * Lq * Egt * L
            out[c] = np.sum(val * t ** 0.5) * dv / np.sqrt(np.pi)
    else:
        raise ValueError(form)
    return {k: float(v) for k, v in out.items()}


def b_moments(par, h: float = 0.005, nodes: int = 24, form: str = "laplace") -> dict:
    """B's moments on each day (arrays over the 365 days): E[B], E[B S_j] (the same for every j) and E[B mu_j(S_j)],
    by Chebyshev interpolation in rho = m / s over the year's range (nodes points), scaled by s and m."""
    _require_no_floor(par)
    p, y, mu = sum_lattice(par, h)
    rho = par["m"] / par["s"]
    a, b = float(rho.min()), float(rho.max())
    if b - a < 1e-9:
        vals = [b_moments_std(a, p, y, mu, form=form)] * 2
        x = np.array([a, b])
        interp = lambda key: np.interp(rho, x, [v[key] for v in vals])
    else:
        k = np.arange(nodes)
        x = 0.5 * (a + b) + 0.5 * (b - a) * np.cos(np.pi * (k + 0.5) / nodes)
        vals = [b_moments_std(xi, p, y, mu, form=form) for xi in x]
        cheb = lambda key: np.polynomial.chebyshev.Chebyshev.fit(x, [v[key] for v in vals], nodes - 1, domain=[a, b])
        interp = lambda key: cheb(key)(rho)
    s = par["s"]
    out = {"B": s * interp("B"), "BS": s * s * interp("S")}
    for j in mu:
        out[f"Bmu_{j}"] = s * s * interp(f"mu_{j}")
    return out


def linear_composite_sets(par, h: float = 0.005, M: dict | None = None) -> dict:
    """{(set, member): the squared partial correlation of O and the member given the set's other members and the
    time of year}, for each set with the composite in place of one specialist, from the within-day covariances of
    (O, B, S_fast, S_inter, S_base) averaged over the days."""
    M = M or b_moments(par, h)
    comps = list(par["shares"])
    s2, m = par["s"] ** 2, par["m"]
    names = ["O", "B"] + comps
    n = len(names)
    cov = np.zeros((n, n))
    cov[0, 0] = np.mean(_var_obs(par))
    covOB = sum(M[f"Bmu_{j}"] for j in comps)                       # Cov(T, B) = sum_k E[B mu_k(S_k)]
    varB = (m ** 2 + s2) - M["B"] ** 2                              # E[B^2] = E[S^2] = m^2 + s^2
    covBS = M["BS"] - m * M["B"]
    cov[0, 1] = cov[1, 0] = np.mean(covOB)
    cov[1, 1] = np.mean(varB)
    for a, c in enumerate(comps, start=2):
        cov[0, a] = cov[a, 0] = np.mean(s2) * par["shares"][c]
        cov[a, a] = np.mean(s2)
        cov[1, a] = cov[a, 1] = np.mean(covBS)
    out = {}
    for dropped in comps:
        members = ["B"] + [c for c in comps if c != dropped]
        idx = [names.index(x) for x in members]
        for x in members:
            i = names.index(x)
            out[(f"B for {dropped}", x)] = _partial_r2(cov, 0, i, [g for g in idx if g != i])
    return out


# ------------------------------------------------------------------ a part given the composite and the other part
#
# In the set with the composite in place of specialist b, given (B, S_c) the remaining information on (S_a, S_b) is
# R^2 = S_a^2 + S_b^2 = 3 B^2 - S_c^2. With the specialists independent, E[T | S_c, R] = m + mu_c(S_c) + nu(R),
# nu(R) = E[mu_a(S_a) + mu_b(S_b) | R], so, pooled over the days, the nonlinear share of S_a given (B, S_c) is
#   sum_d s^2 (A_a + A_b - N) / sum_d (Var O - s^2 (A_c + N)),  N = E[nu(R)^2] / s^2 (in units of s).
# (B, S_a, S_c) determine (S_a, S_b, S_c), so the full set's conditional mean is the base set's. B's own share given
# (S_a, S_c) equals S_b's in the base set exactly, because given (S_a, S_c), B and S_b determine each other.
# N is computed on the lattice of pairs (S_a, S_b), binned on R: the conditional mean given the bin converges to
# nu(R) as the lattice and the bins narrow.

def arc_moment_std(rho: float, p, y, mu_a, mu_b, bin_width: float, p_min: float = 1e-14, chunk: int = 400) -> float:
    """N(rho) = E[E[mu_a(Y_a) + mu_b(Y_b) | (rho + Y_a)^2 + (rho + Y_b)^2]^2], in units of s, with Y_a and Y_b
    independent copies of the lattice Y, binned on R = sqrt((rho + Y_a)^2 + (rho + Y_b)^2)."""
    k = p > p_min
    p, sa, ma, mb = p[k] / p[k].sum(), rho + y[k], mu_a[k], mu_b[k]
    rmax = np.sqrt(2) * sa.max() + bin_width
    nb = int(np.ceil(rmax / bin_width)) + 1
    W = np.zeros(nb)
    G = np.zeros(nb)
    for i in range(0, p.size, chunk):
        r = np.sqrt(sa[i:i + chunk, None] ** 2 + sa[None, :] ** 2)
        idx = np.floor(r / bin_width).astype(np.int64).ravel()
        w = (p[i:i + chunk, None] * p[None, :]).ravel()
        g = (ma[i:i + chunk, None] + mb[None, :]).ravel()
        W += np.bincount(idx, weights=w, minlength=nb)
        G += np.bincount(idx, weights=w * g, minlength=nb)
    ok = W > 0
    return float(np.sum(G[ok] ** 2 / W[ok]))


def nonlinear_composite_sets(par, h: float = 0.01, bin_width: float | None = None, nodes: int = 12,
                             A: dict | None = None) -> dict:
    """{(set, member): the share of the variation of O left by E[O | the other two members, d] that E[O | the
    set, d] explains, pooled over the days}, for each set with the composite in place of one specialist."""
    _require_no_floor(par)
    bin_width = bin_width or h
    p, y, mu = sum_lattice(par, h)
    comps = list(par["shares"])
    A = A or {c: float(np.sum(p * mu[c] ** 2)) for c in comps}
    base = nonlinear_base(par, A=A)
    rho = par["m"] / par["s"]
    a, b = float(rho.min()), float(rho.max())
    kk = np.arange(nodes)
    x = 0.5 * (a + b) + 0.5 * (b - a) * np.cos(np.pi * (kk + 0.5) / nodes)
    s2, vo = par["s"] ** 2, _var_obs(par)
    out = {}
    for dropped in comps:
        rest = [c for c in comps if c != dropped]
        out[(f"B for {dropped}", "B")] = base[dropped]           # exact: B and S_dropped determine each other
        for member in rest:
            other = next(c for c in rest if c != member)        # the part given with B
            # given (B, S_other): nu over the pair (S_member, S_dropped)
            vals = [arc_moment_std(xi, p, y, mu[member], mu[dropped], bin_width) for xi in x]
            N = np.polynomial.chebyshev.Chebyshev.fit(x, vals, nodes - 1, domain=[a, b])(rho)
            num = np.sum(s2 * (A[member] + A[dropped] - N))
            den = np.sum(vo - s2 * (A[other] + N))
            out[(f"B for {dropped}", member)] = float(num / den)
    return out


# ------------------------------------------------------------------ free-form scale, base set
#
# I(O; S_j | S_-j, d) = h(log O | S_-j, d) - h(log O | S, d) (the chain rule; mutual information is unchanged by
# the logarithm, a one-to-one map of O > 0). On day d, log O = log s + log T' + log w, T' = rho + sum_k X_k in units
# of s, log w Gaussian with standard deviation sd = sigma_O / 2. Given the observed specialists, T' is rho plus the
# sum of independent posteriors of their own components and the priors of the others, so each conditional entropy
# is an average over the observed specialists' values of the entropy of a known one-dimensional mixture. The
# posteriors do not depend on rho, so one convolution serves every rho. The days are pooled as the tier pools the
# record: the conditional mutual information given the time of year is the mean over the days.

def _component_lattices(par, h):
    w, k = par["shares"], par["skews"]
    lat = {}
    for c in w:
        o, p, m1 = cells(k[c], np.sqrt(w[c]), h)
        v = np.where(p > 0, m1 / np.where(p > 0, p, 1.0), o + h * (np.arange(p.size) + 0.5))
        lat[c] = (o, p / p.sum(), v)
    return lat


def _sum_mixture(parts):
    """(q, v): the distribution of a sum of independent lattice variables given as (q, v) on aligned index
    lattices of one cell width: probabilities and the conditional mean of the sum in each summed cell."""
    q, s = parts[0][1], parts[0][1] * parts[0][2]
    for _, qi, vi in parts[1:]:
        s = np.convolve(s, qi) + np.convolve(q, qi * vi)
        q = np.convolve(q, qi)
    keep = q > 0
    return q[keep], s[keep] / q[keep]


def _entropy_log(q, t, sd, du):
    """h(log t + sd Z) for t > 0 with probabilities q (Z standard normal): the masses placed on a grid of step du in
    log t by linear sharing between neighbours, convolved with the sampled normal density, integrated."""
    bad = t <= 0
    if bad.any():
        if q[bad].sum() > 1e-12:
            raise ValueError(f"probability {q[bad].sum():.2e} at or below zero flow: the floor binds")
        q, t = q[~bad] / q[~bad].sum(), t[~bad]
    ell = np.log(t)
    lo = ell.min() - 9 * sd
    n = int(np.ceil((ell.max() + 9 * sd - lo) / du)) + 2
    x = (ell - lo) / du
    i = np.floor(x).astype(int)
    f = x - i
    g = np.zeros(n)
    np.add.at(g, i, q * (1 - f))
    np.add.at(g, i + 1, q * f)
    kx = np.arange(-int(np.ceil(9 * sd / du)), int(np.ceil(9 * sd / du)) + 1) * du
    ker = np.exp(-0.5 * (kx / sd) ** 2)
    ker /= ker.sum()
    dens = fftconvolve(g, ker, mode="same") / du
    dens = dens[dens > 1e-300]
    return float(-np.sum(dens * np.log(dens)) * du)


def free_form_base(par, h: float = 0.02, n_nodes: int = 16, rho_nodes: int = 6, du_frac: float = 1 / 12,
                   return_nodes: bool = False, lattices=None) -> dict:
    """{member: I(O; S_j | S_-j, time of year) in nats, pooled over the days}, from Chebyshev nodes in rho."""
    _require_no_floor(par)
    lat = _component_lattices(par, h)
    comps = list(lat)
    sd = par["obs_sd"] / 2.0
    du = sd * du_frac
    rho = par["m"] / par["s"]
    a, b = float(rho.min()), float(rho.max())
    if b - a < 1e-9:                                        # rho constant over the year
        rho_nodes = 1
    kk = np.arange(rho_nodes)
    xs = 0.5 * (a + b) + 0.5 * (b - a) * np.cos(np.pi * (kk + 0.5) / rho_nodes)
    L = _Lattices(par, h) if lattices is None else lattices
    post = {c: L.quantile_posteriors(c, n_nodes) for c in comps}
    prior = {c: (lat[c][0], lat[c][1], lat[c][2]) for c in comps}

    def cond_entropy(observed):
        """E over the observed specialists of h(log O | them), at every rho node (array)."""
        import itertools
        tot = np.zeros(rho_nodes)
        lists = [list(zip(post[c][0], post[c][1])) for c in observed]
        unobserved = [prior[c] for c in comps if c not in observed]
        for combo in itertools.product(*lists):
            wt = np.prod([w for w, _ in combo])
            q, v = _sum_mixture([pp for _, pp in combo] + unobserved)
            for r, x in enumerate(xs):
                t = x + v
                tot[r] += wt * _entropy_log(q, t, sd, du)
        return tot

    full = cond_entropy(comps)
    out, nodes = {}, {}
    for c in comps:
        part = cond_entropy([o for o in comps if o != c])
        vals = part - full
        nodes[c] = vals
        if rho_nodes == 1:
            out[c] = float(vals[0])
            continue
        fit = np.polynomial.chebyshev.Chebyshev.fit(xs, vals, rho_nodes - 1, domain=[a, b])
        out[c] = float(np.mean(fit(rho)))
    return (out, nodes) if return_nodes else out


def linfoot(i_nats: float) -> float:
    """Linfoot's (1957) informational coefficient of correlation, r_I^2 = 1 - exp(-2 I): the free-form share in the
    acceptance floor's units."""
    return float(1.0 - np.exp(-2.0 * i_nats))


# ------------------------------------------------------------------ free-form scale, the sets with the composite
#
# In the set with the composite in place of specialist b: I(O; B | S_a, S_c) = I(O; S_b | S_a, S_c) exactly (given
# S_a and S_c, B and S_b determine each other), and I(O; S_a | B, S_c) = h(log O | S_c, R) - h(log O | S), with
# R^2 = S_a^2 + S_b^2 = 3 B^2 - S_c^2 (conditioning on (B, S_c) is conditioning on (S_c, R)). Given R, the pair lies on
# the quarter circle rho + Y_a = R cos(theta), rho + Y_b = R sin(theta); the angle's density is proportional to
# f_Y(R cos(theta) - rho) f_Y(R sin(theta) - rho) (the arc's Jacobian R is constant along it), and given the angle
# X_a and X_b have their exact posteriors. So X_a + X_b given R is a mixture over the arc, and T' given (S_c, R) is
# rho plus X_c's posterior plus that mixture. The outer averages run over S_c's and R's distributions; R's depends
# on rho, so this term is computed at each rho node.

class _Lattices:
    """Each specialist's distribution and the exact posteriors of its own component, in units of s.

    The densities involved are sums of Pearson III components, and a component whose gamma shape 4/k^2 is below one
    has an unbounded density at its lower bound. A posterior p(x | y), proportional to f_X(x) f_E(y - x), is
    therefore computed with the lattice on whichever side is rough and the exact density of the smoothest
    component (the largest shape, which must exceed one) evaluated pointwise on the other: for the smoothest
    component's own specialist, the lattice of the copies' sum E and f_X exact; for any other, the lattice of X_j and
    f_E as the lattice of E's remaining components convolved with the smoothest component's exact density. The
    specialists' common density f_Y and distribution function F_Y are formed the same way."""

    def __init__(self, par, h):
        self.h = h
        self.lat = _component_lattices(par, h)
        self.comps = list(self.lat)
        k = par["skews"]
        shape = {c: (np.inf if abs(k[c]) <= 1e-6 else 4.0 / k[c] ** 2) for c in self.comps}
        self.smooth = max(self.comps, key=lambda c: shape[c])
        if shape[self.smooth] <= 1.0:
            raise NotImplementedError("no component with a bounded density")
        c, sc = self.smooth, np.sqrt(par["shares"][self.smooth])
        if np.isinf(shape[c]):
            self.pdf = lambda x: norm.pdf(x / sc) / sc
            self.cdf = lambda x: norm.cdf(x / sc)
        else:
            a = shape[c]
            self.pdf = lambda x: gamma_dist.pdf(x / sc * np.sqrt(a) + a, a) * np.sqrt(a) / sc
            self.cdf = lambda x: gamma_dist.cdf(x / sc * np.sqrt(a) + a, a)
        rough = [o for o in self.comps if o != c]
        self.R = self._mix(rough)                         # the lattice of the rough components' sum
        self.E = {j: self._mix([o for o in self.comps if o != j and o != c]) for j in self.comps if j != c}
        self.Ec = self._mix(rough)                        # the copies' sum for the smooth component's specialist
        lower = sum(self.lat[o][2][0] for o in self.comps)
        lo = lower - h
        hi = sum(self.lat[o][2][-1] for o in self.comps) + h
        self.ys = np.linspace(lo, hi, int(np.ceil((hi - lo) / (h / 4))) + 1)
        self.Fy = np.array([self.FY_exact(v) for v in self.ys])

    def _mix(self, comps):
        if not comps:
            return np.array([1.0]), np.array([0.0])
        q, v = _sum_mixture([(None, self.lat[o][1], self.lat[o][2]) for o in comps])
        return q, v

    def fY(self, yv):
        q, v = self.R
        yv = np.atleast_1d(yv)
        return self.pdf(yv[:, None] - v[None, :]) @ q

    def FY_exact(self, yv):
        q, v = self.R
        return float(q @ self.cdf(yv - v))

    def FY(self, yv):
        return np.interp(yv, self.ys, self.Fy, left=0.0, right=1.0)

    def posterior(self, j, yv):
        """(q, v): X_j's posterior given Y_j = yv, as atoms on a lattice of width h."""
        if j == self.smooth:
            qe, ve = self.Ec
            w = qe * self.pdf(yv - ve)
            v = yv - ve
            w, v = w[::-1], v[::-1]                       # increasing v, one cell apart
        else:
            _, px, vx = self.lat[j]
            w, v = px * self._fE_table(j)(yv - vx), vx
        if not np.isfinite(yv) or not (w.sum() > 0):
            raise ValueError(f"no posterior mass at y = {yv}")
        nz = np.flatnonzero(w > w.max() * 1e-13)
        a, b = nz[0], nz[-1] + 1
        return w[a:b] / w[a:b].sum(), v[a:b]

    def _fE_table(self, j):
        """The copies' density f_E for specialist j (not the smoothest component's), tabulated once on a grid of
        step h / 8 and interpolated linearly: the lattice of E's rough part convolved with the smooth component's
        exact density, which is bounded and smooth."""
        cache = self.__dict__.setdefault("_fE_cache", {})
        if j not in cache:
            qe, ve = self.E[j]
            _, _, vx = self.lat[j]
            lo = self.ys[0] - vx.max() - self.h
            hi = self.ys[-1] - vx.min() + self.h
            grid = np.arange(lo, hi + self.h / 8, self.h / 8)
            vals = np.concatenate([self.pdf(grid[i:i + 2000, None] - ve[None, :]) @ qe
                                   for i in range(0, grid.size, 2000)])
            cache[j] = lambda e, g=grid, f=vals: np.interp(e, g, f, left=0.0, right=0.0)
        return cache[j]

    def quantile_posteriors(self, j, n_nodes, tail_power: float = 1.0):
        """Gauss-Legendre nodes on S_j's probability scale, with weights, and the posterior at each node. With
        tail_power p > 1 the nodes are mapped by u = 1 - (1 - t)^p, which gathers them in the upper tail, where the
        second moments of a skewed flow are decided."""
        t, w = _gl01(n_nodes)
        u, w = 1 - (1 - t) ** tail_power, w * tail_power * (1 - t) ** (tail_power - 1)
        out = []
        for ui in u:
            a, b = self.ys[0], self.ys[-1]
            for _ in range(80):
                mid = 0.5 * (a + b)
                a, b = (mid, b) if self.FY_exact(mid) < ui else (a, mid)
            q, v = self.posterior(j, 0.5 * (a + b))
            out.append((None, q, v))
        return w, out


def _gl01(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2


def _r_quantiles(L: _Lattices, rho, n):
    """Nodes on R's probability scale (R = sqrt((rho + Y_a)^2 + (rho + Y_b)^2), Y_a and Y_b independent), with
    weights: P(R <= r) = E[F_Y(sqrt(r^2 - (rho + Y_a)^2) - rho); rho + Y_a < r], Y_a on the fine grid of F_Y. The
    Gauss-Legendre nodes are mapped by u = 3t^2 - 2t^3, which gathers them at both ends, where E[X_a + X_b | R]
    changes fastest."""
    yg = L.ys
    pg = np.diff(L.Fy, prepend=0.0)
    s_ = rho + yg

    def F(r):
        inside = s_ < r
        return float(pg[inside] @ L.FY(np.sqrt(np.maximum(r * r - s_[inside] ** 2, 0.0)) - rho))

    t, w = _gl01(n)
    u, w = 3 * t ** 2 - 2 * t ** 3, w * 6 * t * (1 - t)
    lo, hi = np.sqrt(2) * max(s_.min(), 0.0), np.sqrt(2) * s_.max()
    out = []
    for ui in u:
        a, b = lo, hi
        for _ in range(70):
            mid = 0.5 * (a + b)
            a, b = (mid, b) if F(mid) < ui else (a, mid)
        out.append(0.5 * (a + b))
    return np.array(out), w


def _arc_mixture(L: _Lattices, a, b, rho, r, n_theta):
    """The distribution of X_a + X_b given R = r: atoms (q, v) of a mixture over the arc, and E[X_a + X_b | r].
    Y's density is singular at its lower bound when a gamma-like component dominates, and that bound is reached at
    the arc's ends. So the arc is split at its middle, and each half is integrated over the probability scale of the
    specialist that reaches its bound there: on the half where Y_b is the smaller, with v = F_Y(Y_b), the arc's
    density in v is proportional to f_Y(Y_a) r / (rho + Y_a), which stays bounded."""
    c0 = rho + L.ys[int(np.searchsorted(L.Fy, 1e-15))]
    half = r / np.sqrt(2) - rho                          # Y at the middle of the arc
    pts = []                                             # (Y_a, Y_b, weight)
    v_hi = float(L.FY(half))
    if r <= np.sqrt(2) * c0 or v_hi <= 0:
        pts = [(half, half, 1.0)]
    else:
        u, w = _gl01(n_theta)
        v = v_hi * u
        y_small = np.interp(v, L.Fy, L.ys)
        y_big = np.sqrt(np.maximum(r * r - (rho + y_small) ** 2, 0.0)) - rho
        wt = w * v_hi * L.fY(y_big) * r / np.maximum(rho + y_big, 1e-300)
        for ys_, yb_, wk in zip(y_small, y_big, wt):
            pts.append((yb_, ys_, wk))                   # the half where Y_b is the smaller
            pts.append((ys_, yb_, wk))                   # its mirror, where Y_a is the smaller
    tot = sum(p_[2] for p_ in pts)
    if tot <= 0:
        pts, tot = [(half, half, 1.0)], 1.0
    qs, vs = [], []
    for ya, yb, wk in pts:
        if wk <= 0:
            continue
        qa, va = L.posterior(a, ya)
        qb, vb = L.posterior(b, yb)
        qs.append(np.outer(qa, qb).ravel() * (wk / tot))
        vs.append((va[:, None] + vb[None, :]).ravel())
    q, v = np.concatenate(qs), np.concatenate(vs)
    return q, v, float(q @ v)


def _binned(q, v, h, origin):
    """Atoms placed on a lattice of width h from origin by linear sharing between neighbours."""
    x = (v - origin) / h
    i = np.floor(x).astype(int)
    f = x - i
    n = int(i.max()) + 2
    g = np.zeros(n)
    np.add.at(g, i, q * (1 - f))
    np.add.at(g, i + 1, q * f)
    return g


def free_form_composite_sets(par, h: float = 0.02, n_nodes: int = 12, n_r: int = 12, n_theta: int = 24,
                             rho_nodes: int = 4, du_frac: float = 1 / 12, base: dict | None = None) -> dict:
    """{(set, member): I(O; member | the set's other members, time of year) in nats, pooled over the days}, for each
    set with the composite in place of one specialist. Also returns, as ("check", pair), the mean over rho nodes of
    E[nu(R)^2] from the arc mixtures, to compare with arc_moment_std."""
    _require_no_floor(par)
    L = _Lattices(par, h)
    comps = L.comps
    sd = par["obs_sd"] / 2.0
    du = sd * du_frac
    rho = par["m"] / par["s"]
    a_, b_ = float(rho.min()), float(rho.max())
    if b_ - a_ < 1e-9:
        rho_nodes = 1
    kk = np.arange(rho_nodes)
    xs = 0.5 * (a_ + b_) + 0.5 * (b_ - a_) * np.cos(np.pi * (kk + 0.5) / rho_nodes)
    base, nodes = free_form_base(par, h, n_nodes, rho_nodes, du_frac, return_nodes=True) if base is None else base
    # h(log O | S) at each rho node, on the same atoms as free_form_base
    import itertools
    post = {c: L.quantile_posteriors(c, n_nodes) for c in comps}
    full = np.zeros(rho_nodes)
    for combo in itertools.product(*[list(zip(post[c][0], post[c][1])) for c in comps]):
        wt = np.prod([w for w, _ in combo])
        q, v = _sum_mixture([pp for _, pp in combo])
        for r_i, x in enumerate(xs):
            full[r_i] += wt * _entropy_log(q, x + v, sd, du)
    out = {}
    for dropped in comps:
        rest = [c for c in comps if c != dropped]
        out[(f"B for {dropped}", "B")] = base[dropped]
    for pair in itertools.combinations(comps, 2):
        a, b = pair
        c = next(x for x in comps if x not in pair)
        cond = np.zeros(rho_nodes)
        nu2 = np.zeros(rho_nodes)
        wc, pc = post[c]
        for r_i, x in enumerate(xs):
            rs, wr = _r_quantiles(L, x, n_r)
            for r, w_r in zip(rs, wr):
                qm, vm, mean = _arc_mixture(L, a, b, x, r, n_theta)
                nu2[r_i] += w_r * mean ** 2
                origin = vm.min() - h
                gm = _binned(qm, vm, h, origin)
                for w_c, (_, qc, vc) in zip(wc, pc):
                    oc = vc.min() - h
                    gc = _binned(qc, vc, h, oc)
                    g = np.clip(np.convolve(gm, gc), 0.0, None)
                    t = x + origin + oc + h * np.arange(g.size)
                    keep = g > 0
                    cond[r_i] += w_r * w_c * _entropy_log(g[keep] / g[keep].sum(), t[keep], sd, du)
        vals = cond - full
        fit = (lambda vv: float(vv[0])) if rho_nodes == 1 else \
            (lambda vv: float(np.mean(np.polynomial.chebyshev.Chebyshev.fit(xs, vv, rho_nodes - 1, domain=[a_, b_])(rho))))
        share = fit(vals)
        # S_a given (B, S_c) lies in the set with B in place of b; S_b given (B, S_c) in the set with B for a
        out[(f"B for {b}", a)] = share
        out[(f"B for {a}", b)] = share
        out[("check", f"{a}+{b}")] = nu2
    return out


# ------------------------------------------------------------------ the convergence runs

FREE_FORM_LADDER = [                                     # (h, n_nodes, n_r, n_theta, rho_nodes): each level finer
    (0.02, 12, 16, 24, 3),
    (0.01, 16, 24, 32, 4),
    (0.005, 24, 32, 48, 5),
]


def free_form_ladder(gauge: str, levels=FREE_FORM_LADDER, log=print) -> dict:
    """Every free-form contribution of the basin's sets at each level of the ladder, with the last difference and,
    where the last two differences shrink geometrically, Aitken's extrapolation."""
    import time
    par = basin(gauge)
    rows = []
    for lv in levels:
        t = time.time()
        out = free_form_composite_sets(par, *lv)
        rows.append({str(k): v for k, v in out.items() if k[0] != "check"})
        log(f"level {lv}: {time.time() - t:.0f} s")
    keys = list(rows[0])
    summary = {}
    for k in keys:
        v = [r[k] for r in rows]
        entry = {"values": v, "last_difference": abs(v[-1] - v[-2]) if len(v) > 1 else None}
        if len(v) >= 3:
            d1, d2 = v[-2] - v[-3], v[-1] - v[-2]
            ratio = d2 / d1 if d1 != 0 else np.nan
            entry["ratio"] = ratio
            if 0 < ratio < 0.75:
                entry["aitken"] = v[-1] + d2 * ratio / (1 - ratio)
        entry["linfoot_finest"] = linfoot(v[-1])
        summary[k] = entry
    return {"gauge": gauge, "levels": [list(l) for l in levels], "contributions": summary}



# ------------------------------------------------------------------ censoring at high flow, base set
#
# Censoring (G.5.3, Censoring; C11): the synthetic observations and the candidate are each censored at the 0.9
# quantile of their own distribution over the year, O* = max(O, t_O) on the analysis scale, and the other members enter
# uncensored. The thresholds are the construction's population quantiles, pooled over the calendar days. One threshold
# serves the whole year, so the answers depend on each day's m and s, not on m/s alone: every quantity is computed on
# each of n_days equally spaced calendar days and averaged over them (the periodic trapezoid rule). On day d, with
# units of s(d): O = s (rho + V) w, log w ~ N(-sd^2/2, sd^2), sd = obs_sd / 2 (E w = 1, E w^2 = exp(obs_sd^2 / 4)), and
# each specialist S_j = m + s Y_j with Y_j = X_j + E_j, the specialists mutually independent. A censored candidate
# below its threshold says only that Y_j <= c_d = (t_C - m) / s, so X_j's posterior there is proportional to
# P(X_j in cell) F_E(c_d - x): the copies' distribution function, which is continuous, from the lattice of all but the
# largest of E's components and that component's exact distribution function.

CENSORING_QUANTILE = 0.9


def _component_cdf(par, c):
    k, sc = par["skews"][c], np.sqrt(par["shares"][c])
    if abs(k) <= 1e-6:
        return lambda x: norm.cdf(x / sc)
    a = 4.0 / k ** 2
    return lambda x: gamma_dist.cdf(x / sc * np.sqrt(a) + a, a)


class _Censored:
    """The posteriors of the base set under censoring, on top of _Lattices."""

    def __init__(self, par, L: _Lattices):
        self.par, self.L = par, L
        self.FE = {}
        for j in L.comps:
            rest = [c for c in L.comps if c != j]
            big = max(rest, key=lambda c: par["shares"][c])
            small = [c for c in rest if c != big]
            q, v = L._mix(small)
            cdf = _component_cdf(par, big)
            self.FE[j] = (q, v, cdf)

    def F_E(self, j, e):
        """The copies' distribution function for specialist j, tabulated once on a grid of step h / 8 and
        interpolated linearly (it is continuous and nondecreasing)."""
        cache = self.__dict__.setdefault("_FE_cache", {})
        if j not in cache:
            q, v, cdf = self.FE[j]
            L = self.L
            _, _, vx = L.lat[j]
            lo = L.ys[0] - vx.max() - L.h
            hi = L.ys[-1] - vx.min() + L.h
            grid = np.arange(lo, hi + L.h / 8, L.h / 8)
            vals = np.concatenate([cdf(grid[i:i + 2000, None] - v[None, :]) @ q for i in range(0, grid.size, 2000)])
            cache[j] = lambda e, g=grid, f=vals: np.interp(e, g, f, left=0.0, right=1.0)
        return cache[j](np.atleast_1d(e))

    def below(self, j, c):
        """(q, v): X_j's posterior given Y_j <= c, on its lattice."""
        _, px, vx = self.L.lat[j]
        w = px * self.F_E(j, c - vx)
        if not w.sum() > 0:
            return None                                   # no mass below c: the candidate is never censored there
        nz = np.flatnonzero(w > w.max() * 1e-13)
        a, b = nz[0], nz[-1] + 1
        return w[a:b] / w[a:b].sum(), vx[a:b]

    def _measure(self):
        """Y's distribution on the fine grid of F_Y: the mass between consecutive grid points at their midpoint."""
        L = self.L
        return 0.5 * (L.ys[1:] + L.ys[:-1]), np.diff(L.Fy)

    def gauss_nodes(self, j, n, c=None):
        """(weights, [(y, q, v)]): the Gauss rule of Y's distribution, or of its part above c (the weights then sum
        to P(Y > c)), and X_j's posterior at each node. The grid cell that holds c keeps only its mass above c,
        from the exact distribution function."""
        L = self.L
        x, w = self._measure()
        total = 1.0
        if c is not None and c > L.ys[0]:
            Fc = L.FY_exact(c)
            k = int(np.searchsorted(L.ys, c))              # the cell (ys[k-1], ys[k]] holds c
            x, w = x[k - 1:].copy(), w[k - 1:].copy()
            w[0] = max(L.FY_exact(L.ys[k]) - Fc, 0.0)
            x[0] = 0.5 * (c + L.ys[k])
            total = 1.0 - Fc
        y, wt = gauss_rule(x, w, n)
        return wt * total, [(yi, *L.posterior(j, yi)) for yi in y]

    def above_nodes(self, j, c, n, tail_power: float = 1.0):
        """Gauss-Legendre nodes on Y_j's probability scale above F_Y(c), with weights summing to 1 - F_Y(c), and the
        posterior at each (tail_power as in _Lattices.quantile_posteriors)."""
        L = self.L
        c = L.ys[0] if c is None else max(c, L.ys[0])
        u0 = L.FY_exact(c)
        t, w = _gl01(n)
        t, w = 1 - (1 - t) ** tail_power, w * tail_power * (1 - t) ** (tail_power - 1)
        u, w = u0 + (1 - u0) * t, w * (1 - u0)
        out = []
        for ui in u:
            # F_Y's inverse: interpolated on its fine grid (step h / 4), then one secant step on the exact F_Y
            y = float(np.interp(ui, L.Fy, L.ys))
            k = int(np.clip(np.searchsorted(L.ys, y), 1, len(L.ys) - 1))
            f0, f1 = L.Fy[k - 1], L.Fy[k]
            fy = L.FY_exact(y)
            if f1 > f0:
                y = float(np.clip(y + (ui - fy) * (L.ys[k] - L.ys[k - 1]) / (f1 - f0), c, L.ys[-1]))
            q, v = L.posterior(j, y)
            out.append((y, q, v))
        return w, out, u0


def gauss_rule(x, w, n):
    """The n-point Gauss rule of the discrete measure sum_k w_k delta(x_k): nodes and weights, exact for polynomials
    of degree up to 2n - 1 (Golub and Welsch, 1969), from the recurrence coefficients by the discretized Stieltjes
    procedure (Gautschi, 2004, section 2.2.3), on x standardized for stability."""
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    keep = w > 0
    x, w = x[keep], w[keep] / w[keep].sum()
    if x.size <= n:
        return x, w
    c, sc = float(w @ x), float(np.sqrt(w @ (x - w @ x) ** 2)) or 1.0
    t = (x - c) / sc
    a, b = np.zeros(n), np.zeros(n)
    p_prev, p = np.zeros_like(t), np.ones_like(t)
    norm_prev, nrm = 1.0, 1.0
    for k in range(n):
        nrm = float(w @ (p * p))
        a[k] = float(w @ (t * p * p)) / nrm
        if k > 0:
            b[k] = nrm / norm_prev
        p_next = (t - a[k]) * p - (b[k] * p_prev if k > 0 else 0.0)
        p_prev, p, norm_prev = p, p_next, nrm
    J = np.diag(a) + np.diag(np.sqrt(b[1:]), 1) + np.diag(np.sqrt(b[1:]), -1)
    ev, V = np.linalg.eigh(J)
    return c + sc * ev, V[0] ** 2


def _days(n_days):
    """n_days equally spaced calendar days (0-based), each with weight 1 / n_days."""
    return np.unique(np.round(np.arange(n_days) * N_DAYS / n_days).astype(int) % N_DAYS)


def censoring_thresholds(par, L: _Lattices, q: float = CENSORING_QUANTILE) -> dict:
    """{'O': t_O, 'S': t_S}: the q quantiles of the synthetic observations and of a specialist, pooled over the
    calendar days (every specialist has the distribution of the synthetic truth)."""
    sd = par["obs_sd"] / 2.0
    mu = -sd * sd / 2
    pg = np.diff(L.Fy, prepend=0.0)
    y = L.ys
    m, s = par["m"], par["s"]
    rho = m / s

    def P_O(t):
        A = np.maximum(rho[:, None] + y[None, :], 1e-300)
        z = (np.log(t / s)[:, None] - np.log(A) - mu) / sd
        return float(np.mean(norm.cdf(z) @ pg))

    def P_S(t):
        return float(np.mean([L.FY_exact(v) for v in (t - m) / s]))

    def solve(P, lo, hi):
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if P(mid) < q else (lo, mid)
        return 0.5 * (lo + hi)

    hi = float(np.max(m + s * y[-1])) * 2
    return {"O": solve(P_O, 1e-9, hi), "S": solve(P_S, float(np.min(m + s * y[0])), hi)}


def _mixed_entropy_log(q, t, sd, du, cut):
    """The entropy of ell* = max(ell, cut), ell = log t + log w (log w ~ N(-sd^2/2, sd^2)), with respect to an atom at
    the cut plus Lebesgue measure above it: -P log P - integral above the cut of f log f, P = P(ell <= cut)."""
    bad = t <= 0
    if bad.any():
        if q[bad].sum() > 1e-12:
            raise ValueError("probability at or below zero flow: the floor binds")
        q, t = q[~bad] / q[~bad].sum(), t[~bad]
    mu = -sd * sd / 2
    ell = np.log(t) + mu
    # the atom's mass exactly, from the normal distribution function at each atom
    P = float(q @ norm.cdf((cut - ell) / sd))
    lo = min(ell.min() - 9 * sd, cut) - du
    n = int(np.ceil((ell.max() + 9 * sd - lo) / du)) + 2
    x = (ell - lo) / du
    i = np.floor(x).astype(int)
    f = x - i
    g = np.zeros(n)
    np.add.at(g, i, q * (1 - f))
    np.add.at(g, i + 1, q * f)
    kx = np.arange(-int(np.ceil(9 * sd / du)), int(np.ceil(9 * sd / du)) + 1) * du
    ker = np.exp(-0.5 * (kx / sd) ** 2)
    ker /= ker.sum()
    dens = fftconvolve(g, ker, mode="same") / du
    grid = lo + du * np.arange(n)
    above = grid > cut
    d = dens[above]
    d = d[d > 1e-300]
    h_above = float(-np.sum(d * np.log(d)) * du)
    return (-P * np.log(P) if P > 0 else 0.0) + h_above


def _censored_moments(q, v, rho, tau, sd):
    """E[max(A w, tau)] and E[max(A w, tau)^2] for A = rho + V, V with atoms (q, v), in units of s (E w = 1)."""
    A = np.maximum(rho + v, 1e-300)
    a = (np.log(tau / A) + sd * sd / 2) / sd
    m1 = tau * norm.cdf(a) + A * norm.cdf(sd - a)
    m2 = tau ** 2 * norm.cdf(a) + A ** 2 * np.exp(sd * sd) * norm.cdf(2 * sd - a)
    return float(q @ m1), float(q @ m2)


def censored_base(par, h: float = 0.02, n_nodes: int = 10, n_above: int = 10, n_days: int = 24,
                  du_frac: float = 1 / 12, quantile: float = CENSORING_QUANTILE, tail_power: float = 1.0,
                  censored_mean: bool = True, days=None) -> dict:
    """{tier: {member: contribution}} of the base set under censoring, each member censored, the others uncensored,
    given the time of year: 'free_form' I(O*; S_j* | S_-j, d) in nats, 'nonlinear' the share of the variation of O*
    left by E[O* | S_-j, d] that E[O* | S_-j, S_j*, d] explains, 'linear' the squared partial correlation of O* and
    S_j* given S_-j, the calendar day and the true censored means E[O* | S_-j, d] and E[S_j* | S_-j, d] (the latter a
    function of d alone, the specialists being independent). Pooled over the days as the uncensored answers are."""
    import itertools
    _require_no_floor(par)
    L = _Lattices(par, h)
    C = _Censored(par, L)
    comps = L.comps
    sd = par["obs_sd"] / 2.0
    du = sd * du_frac
    thr = censoring_thresholds(par, L, quantile)
    days = _days(n_days) if days is None else np.asarray(days)
    # every outer expectation by the Gauss rule of the specialists' own distribution (gauss_rule), which integrates
    # the smooth, skewed integrands' moments far better than equal steps of probability
    post, y_nodes = {}, {}
    for c in comps:
        wq, nodes, _ = C.above_nodes(c, None, n_nodes, tail_power)
        post[c] = (wq, [(None, q, v) for _, q, v in nodes])
        y_nodes[c] = np.array([y for y, _, _ in nodes])
    prior = {c: (L.lat[c][1], L.lat[c][2]) for c in comps}
    pg = np.diff(L.Fy, prepend=0.0)
    res = {t: {c: [] for c in comps} for t in ("free_form", "nonlinear_num", "nonlinear_den", "lin")}
    for d in days:
        m, s = par["m"][d], par["s"][d]
        rho, tau, cut = m / s, thr["O"] / s, np.log(thr["O"] / s)
        c_S = (thr["S"] - m) / s
        # E[O*] and E[O*^2] on the day, in units of s
        EO, EO2 = _censored_moments(pg, L.ys, rho, tau, sd)
        for j in comps:
            others = [c for c in comps if c != j]
            wb = L.FY_exact(c_S)
            bl = C.below(j, c_S)
            if bl is None:
                wb = 0.0
                bl = (np.array([1.0]), np.array([0.0]))       # unused: weight zero
            qb, vb = bl
            wa, above, _ = C.above_nodes(j, c_S, n_above, tail_power)
            H0 = H1 = 0.0
            M0sq = M1sq = 0.0
            Wrows = []                                    # (weight, Y_a, Y_b, g_O) for the linear tier
            for (wa_, pa_), (wb_, pb_) in itertools.product(zip(*post[others[0]]), zip(*post[others[1]])):
                wt = wa_ * wb_
                base = [pa_, pb_]
                # j's prior: E[O* | S_-j]
                q0, v0 = _sum_mixture(base + [(None, *prior[j])])
                H0 += wt * _mixed_entropy_log(q0, rho + v0, sd, du, cut)
                g0, _ = _censored_moments(q0, v0, rho, tau, sd)
                M0sq += wt * g0 * g0
                Wrows.append((wt, g0))
                # E[(M1 - M0)^2] accumulated as squared differences at each node of S_-j, so that the quadrature's
                # error common to M1 and M0 cancels
                # j censored below its threshold
                q1, v1 = _sum_mixture(base + [(None, qb, vb)])
                H1 += wt * wb * _mixed_entropy_log(q1, rho + v1, sd, du, cut)
                g1, _ = _censored_moments(q1, v1, rho, tau, sd)
                M1sq += wt * wb * (g1 - g0) ** 2
                # j above its threshold, observed exactly
                for w_, (_, qa, va) in zip(wa, above):
                    q1, v1 = _sum_mixture(base + [(None, qa, va)])
                    H1 += wt * w_ * _mixed_entropy_log(q1, rho + v1, sd, du, cut)
                    g1, _ = _censored_moments(q1, v1, rho, tau, sd)
                    M1sq += wt * w_ * (g1 - g0) ** 2
            res["free_form"][j].append(H0 - H1)
            res["nonlinear_num"][j].append(s * s * M1sq)
            res["nonlinear_den"][j].append(s * s * (EO2 - M0sq))
            # linear tier, within the day, in units of s: the covariance matrix of (O*, Y_a, Y_b, g_O) from the nodes
            # of (S_a, S_b), and Cov(O*, S_j*), Var(S_j*) from S_j's own posterior with the others at their priors
            ya, yb = y_nodes[others[0]], y_nodes[others[1]]
            wts = np.array([r[0] for r in Wrows])
            G = np.array([r[1] for r in Wrows])
            YA = np.repeat(ya, len(yb))
            YB = np.tile(yb, len(ya))
            X = np.column_stack([G, YA, YB]) if censored_mean else np.column_stack([YA, YB])
            mean = wts @ X
            Xc = X - mean
            covW = (Xc * wts[:, None]).T @ Xc                      # Cov of (g, Y_a, Y_b); Cov(O*, .) = Cov(g, .)
            # Cov(O*, S_j*) and Var(S_j*): S_j* = s max(rho + Y_j, c_S + rho) in units of s
            rest = [(None, *prior[o]) for o in others]
            qo, vo = _sum_mixture(rest + [(None, qb, vb)])
            gb, _ = _censored_moments(qo, vo, rho, tau, sd)
            cstar_b = rho + c_S
            E_CO = wb * cstar_b * gb
            E_C = wb * cstar_b
            E_C2 = wb * cstar_b ** 2
            for w_, (y, qa, va) in zip(wa, above):
                qo, vo = _sum_mixture(rest + [(None, qa, va)])
                ga, _ = _censored_moments(qo, vo, rho, tau, sd)
                E_CO += w_ * (rho + y) * ga
                E_C += w_ * (rho + y)
                E_C2 += w_ * (rho + y) ** 2
            covOC = E_CO - E_C * EO
            varC = E_C2 - E_C ** 2
            varO = EO2 - EO ** 2
            covWO = covW[0] if censored_mean else (Xc * wts[:, None]).T @ (G - wts @ G)
            res["lin"][j].append((s * s * varO, s * s * covW, s * s * covWO, s * s * covOC, s * s * varC))
    out = {"free_form": {}, "nonlinear": {}, "linear": {}, "thresholds": thr,
           "free_form_by_day": {j: list(map(float, res["free_form"][j])) for j in comps}}
    for j in comps:
        out["free_form"][j] = float(np.mean(res["free_form"][j]))
        out["nonlinear"][j] = float(np.sum(res["nonlinear_num"][j]) / np.sum(res["nonlinear_den"][j]))
        varO = sum(r[0] for r in res["lin"][j])
        covW = sum(r[1] for r in res["lin"][j])
        covWO = sum(r[2] for r in res["lin"][j])                     # Cov(W, O*) = Cov(W, g) = first row of covW
        covOC = sum(r[3] for r in res["lin"][j])
        varC = sum(r[4] for r in res["lin"][j])
        resid = varO - covWO @ np.linalg.solve(covW, covWO)
        out["linear"][j] = float(covOC ** 2 / (resid * varC))
    return out


# ------------------------------------------------------------------ censoring, the moment tiers by product integration
#
# The nonlinear and linear answers are second moments of conditional means of a heavily skewed series, which
# quadrature on the probability scale integrates poorly. Here every conditional mean is evaluated on a grid of each
# specialist's values and integrated against Y's exact masses on the fine grid of F_Y, with the conditional mean
# interpolated linearly between grid values (product integration: Davis and Rabinowitz, 1984, section 2.5). The
# specialists are independent, so the weights of several of them are products. A conditional mean
# E[max(s (rho + V) w, t_O) | .] is phi(rho + V) averaged over V's distribution, phi(A) = E[max(A w, tau)]; V is the
# sum of independent posteriors, so with each posterior placed on one lattice of width h (by linear sharing, which
# keeps its mean), the mean is a convolution of the posteriors dotted with phi on the lattice.

def _grid_nodes(L: _Lattices, n_grid: int, z_lo: float = -6.0, z_hi: float = 7.5):
    """Y values at n_grid points equally spaced in the normal score of F_Y, from Y's lower bound into its upper
    tail as far as F_Y is resolved, both ends included."""
    z = np.linspace(z_lo, z_hi, n_grid - 2)
    u = norm.cdf(z)
    ys = np.interp(u, L.Fy, L.ys)
    first = L.ys[int(np.searchsorted(L.Fy, 1e-14))]          # the lowest value with posterior mass
    last = L.ys[min(int(np.searchsorted(L.Fy, 1 - 1e-14)), len(L.ys) - 1)]
    return np.unique(np.clip(np.concatenate([[first], ys, [last]]), first, last))


def _pl_weights(nodes, x, w):
    """Weights on the nodes such that sum_i W_i f(nodes_i) = sum_k w_k f~(x_k), f~ the piecewise-linear interpolant
    of f on the nodes (x clipped to the nodes' range)."""
    x = np.clip(x, nodes[0], nodes[-1])
    i = np.clip(np.searchsorted(nodes, x, side="right") - 1, 0, len(nodes) - 2)
    f = (x - nodes[i]) / (nodes[i + 1] - nodes[i])
    W = np.zeros(len(nodes))
    np.add.at(W, i, w * (1 - f))
    np.add.at(W, i + 1, w * f)
    return W


def _place(q, v, h):
    """(offset, g): atoms placed on the lattice n h by linear sharing; offset is the first index."""
    x = v / h
    o = int(np.floor(x.min()))
    i = np.floor(x).astype(int) - o
    f = x - np.floor(x)
    g = np.zeros(int(i.max()) + 2)
    np.add.at(g, i, q * (1 - f))
    np.add.at(g, i + 1, q * f)
    return o, g


def _interp_matrix(nodes, x):
    """The matrix I with (I f)_k the piecewise-linear interpolant of f (given on the nodes) at x_k."""
    x = np.clip(x, nodes[0], nodes[-1])
    i = np.clip(np.searchsorted(nodes, x, side="right") - 1, 0, len(nodes) - 2)
    f = (x - nodes[i]) / (nodes[i + 1] - nodes[i])
    M = np.zeros((x.size, len(nodes)))
    M[np.arange(x.size), i] = 1 - f
    M[np.arange(x.size), i + 1] += f
    return M


def _coarse(x, w, group):
    """The fine grid's masses merged in consecutive groups: each group's mass and mean."""
    n = (x.size // group) * group
    xs, ws = x[:n].reshape(-1, group), w[:n].reshape(-1, group)
    W = ws.sum(1)
    X = np.where(W > 0, (xs * ws).sum(1) / np.where(W > 0, W, 1), xs.mean(1))
    if n < x.size:
        W = np.append(W, w[n:].sum())
        X = np.append(X, (x[n:] @ w[n:]) / w[n:].sum() if w[n:].sum() > 0 else x[n:].mean())
    return X, W


def _sum_range(L: _Lattices, h):
    """Lattice indices that hold any sum of three posteriors: from three times Y's lowest value to three times its
    highest, with a margin (a posterior of X_j given Y_j = y lies within Y's range, shifted by the copies' range)."""
    span_lo = 3 * (L.ys[0] - (L.ys[-1] - L.ys[0])) 
    span_hi = 3 * (2 * L.ys[-1] - L.ys[0])
    return int(np.floor(span_lo / h)) - 20, int(np.ceil(span_hi / h)) + 20


def _above(ys, Fy, c, group: int = 1, F=None):
    """Y's masses above c: the cells of the fine grid (edges ys, distribution function Fy at them) that lie above c,
    the cell that holds c cut at c (its mass F(upper edge) - F(c), at the middle of its part above c), merged in
    groups of `group` cells (each group's mass and mean). The masses sum to 1 - F(c) exactly, and no mass below c
    is counted: an earlier version kept a straddling group whole and rescaled every mass above c to the right
    total, which shrank the upper tail (22 Dec)."""
    F = (lambda v: float(np.interp(v, ys, Fy, left=0.0, right=1.0))) if F is None else F
    if c <= ys[0]:
        x, w = 0.5 * (ys[1:] + ys[:-1]), np.diff(Fy)
    else:
        k = int(np.searchsorted(ys, c))                    # ys[k-1] < c <= ys[k]
        if k >= len(ys):
            return np.array([]), np.array([])
        first_w = max(float(Fy[k]) - F(c), 0.0)
        x = np.concatenate([[0.5 * (c + ys[k])], 0.5 * (ys[k + 1:] + ys[k:-1])])
        w = np.concatenate([[first_w], np.diff(Fy[k:])])
    if group > 1 and x.size > group:
        idx = np.arange(0, x.size, group)
        W = np.add.reduceat(w, idx)
        X = np.add.reduceat(w * x, idx) / np.where(W > 0, W, 1.0)
        X = np.where(W > 0, X, np.add.reduceat(x, idx) / np.diff(np.append(idx, x.size)))
        return X, W
    return x, w


def censored_moment_tiers(par, h: float = 0.02, n_grid: int = 40, n_days: int = 24, group: int = 8,
                          quantile: float = CENSORING_QUANTILE, censored_mean: bool = True, n_band: int = 0,
                          band_pad: float = 0.3, days=None, raw: bool = False):
    """{'nonlinear': {...}, 'linear': {...}} for the base set under censoring, defined as in censored_base, by
    product integration over the specialists' exact distribution: each conditional mean is computed on a grid of
    the specialists' values, interpolated linearly to Y's masses (the fine grid of F_Y, merged in groups), and its
    moments are taken there, so that a mean that grows into the skewed tail is squared after interpolation, not
    before."""
    _require_no_floor(par)
    L = _Lattices(par, h)
    C = _Censored(par, L)
    comps = L.comps
    sd = par["obs_sd"] / 2.0
    thr = censoring_thresholds(par, L, quantile)
    days = _days(n_days) if days is None else np.asarray(days)
    x_f, w_f = C._measure()
    xc, wc = _coarse(x_f, w_f, group)
    nodes = _grid_nodes(L, n_grid)
    if n_band:
        # the conditional means bend where the flow crosses the thresholds: (t - m) / s over the year, in Y's units
        cs = np.concatenate([(thr["S"] - par["m"]) / par["s"], (thr["O"] - par["m"]) / par["s"]])
        band = np.linspace(cs.min() - band_pad, cs.max() + band_pad, n_band)
        nodes = np.unique(np.clip(np.concatenate([nodes, band]), nodes[0], nodes[-1]))
    I = _interp_matrix(nodes, xc)
    EY, EY2 = float(w_f @ x_f), float(w_f @ x_f ** 2)
    G = {c: [_place(*L.posterior(c, y), h) for y in nodes] for c in comps}
    P = {c: _place(L.lat[c][1], L.lat[c][2], h) for c in comps}
    lo, hi = _sum_range(L, h)
    n_abs = np.arange(lo, hi + 1)
    acc = {c: {"num": 0.0, "den": 0.0, "lin": []} for c in comps}
    for d in days:
        m, s = par["m"][d], par["s"][d]
        rho, tau = m / s, thr["O"] / s
        c_S = (thr["S"] - m) / s
        A = np.maximum(rho + n_abs * h, 1e-300)
        a = (np.log(tau / A) + sd * sd / 2) / sd
        phi = tau * norm.cdf(a) + A * norm.cdf(sd - a)
        EO, EO2 = _censored_moments(w_f, x_f, rho, tau, sd)
        Fc = L.FY_exact(c_S) if c_S > L.ys[0] else 0.0
        xa, wa_ = _above(L.ys, L.Fy, c_S, group, L.FY_exact)          # Y's masses above c_S, exactly
        xa1, wa1 = _above(L.ys, L.Fy, c_S, 1, L.FY_exact)            # the same on the fine grid
        up = np.unique(np.concatenate([[max(c_S, nodes[0])], nodes[nodes > c_S]]))
        Iup = _interp_matrix(up, xa)
        E_C = Fc * (rho + c_S) + float(wa1 @ (rho + xa1))
        E_C2 = Fc * (rho + c_S) ** 2 + float(wa1 @ (rho + xa1) ** 2)

        def Phi(o, g):
            return o, np.correlate(phi, g, mode="valid")

        def M(oab, gab, Pk):
            ok, cor = Pk
            st = oab + ok - lo
            assert st >= 0, 'lattice range too small'
            return float(gab @ cor[st:st + gab.size])

        for j in comps:
            a_, b_ = [c for c in comps if c != j]
            Pj = Phi(*P[j])
            bl = C.below(j, c_S) if Fc > 0 else None
            Pb = Phi(*_place(*bl, h)) if bl is not None else None
            Pa = [Phi(*_place(*L.posterior(j, y), h)) for y in up]
            M0 = np.zeros((len(nodes), len(nodes)))
            D = np.zeros_like(M0)
            for ia, (oa, ga) in enumerate(G[a_]):
                for ib, (ob, gb) in enumerate(G[b_]):
                    gab = np.convolve(ga, gb)
                    oab = oa + ob
                    m0 = M(oab, gab, Pj)
                    M0[ia, ib] = m0
                    m1 = np.array([M(oab, gab, Pk) for Pk in Pa])
                    t = float(wa_ @ (Iup @ m1 - m0) ** 2)
                    if Pb is not None:
                        t += Fc * (M(oab, gab, Pb) - m0) ** 2
                    D[ia, ib] = t
            F0 = I @ M0 @ I.T                              # E[O* | S_-j] at the specialists' masses
            EM0 = float(wc @ F0 @ wc)
            EM0sq = float(wc @ (F0 ** 2) @ wc)
            acc[j]["num"] += s * s * float(wc @ (I @ D @ I.T) @ wc)
            acc[j]["den"] += s * s * (EO2 - EM0sq)
            covW = np.zeros((3, 3))
            covW[0, 0] = EM0sq - EM0 ** 2
            covW[0, 1] = covW[1, 0] = float((wc * xc) @ F0 @ wc) - EM0 * EY
            covW[0, 2] = covW[2, 0] = float(wc @ F0 @ (wc * xc)) - EM0 * EY
            covW[1, 1] = covW[2, 2] = EY2 - EY ** 2
            gpp = np.convolve(P[a_][1], P[b_][1])
            opp = P[a_][0] + P[b_][0]
            mj = np.array([M(opp, gpp, Pk) for Pk in Pa])
            E_CO = float(wa1 @ ((rho + xa1) * (_interp_matrix(up, xa1) @ mj)))
            if Pb is not None:
                E_CO += Fc * (rho + c_S) * M(opp, gpp, Pb)
            covOC = E_CO - E_C * EO
            varC = E_C2 - E_C ** 2
            cw = covW if censored_mean else covW[1:, 1:]
            cwo = covW[0] if censored_mean else covW[0, 1:]
            acc[j]["lin"].append((s * s * (EO2 - EO ** 2), s * s * cw, s * s * cwo, s * s * covOC, s * s * varC))
    return acc if raw else _moment_answers(acc, thr)


def _moment_answers(acc, thr):
    """The nonlinear shares and the linear partial correlations from the days' sums (several day sets' accumulators
    are combined by adding them first)."""
    out = {"nonlinear": {}, "linear": {}, "thresholds": thr}
    for j in acc:
        out["nonlinear"][j] = float(acc[j]["num"] / acc[j]["den"])
        rows = acc[j]["lin"]
        varO = sum(r[0] for r in rows)
        cw = sum(r[1] for r in rows)
        cwo = sum(r[2] for r in rows)
        resid = varO - cwo @ np.linalg.solve(cw, cwo)
        out["linear"][j] = float(sum(r[3] for r in rows) ** 2 / (resid * sum(r[4] for r in rows)))
    return out


def _combine(accs):
    tot = {}
    for a in accs:
        for j, v in a.items():
            t = tot.setdefault(j, {"num": 0.0, "den": 0.0, "lin": []})
            t["num"] += v["num"]
            t["den"] += v["den"]
            t["lin"] += v["lin"]
    return tot


def _censored_chunk(args):
    """Every censored answer's sums over one set of days (the free-form answers as values by day)."""
    gauge, days, lv, skip_base, moments_only = args
    par = basin(gauge)
    out = {}
    if moments_only:
        # the base set's and the censored composite's nonlinear and linear answers only (rerun after the 22 Dec fix
        # of the masses above the threshold; the free-form answers and the parts given B did not use them)
        out["mt"] = censored_moment_tiers(par, days=days, raw=True, **lv["base_mt"])
        out["B_raw"] = censored_composite_B(par, days=days, tiers=("nonlinear", "linear"), **lv["B"])["raw"]
        return out
    if not skip_base:
        out["ff"] = censored_base(par, days=days, **lv["base_ff"])["free_form_by_day"]
        out["mt"] = censored_moment_tiers(par, days=days, raw=True, **lv["base_mt"])
    B = censored_composite_B(par, days=days, **lv["B"])
    out["B_ff"] = B["free_form_by_day"]
    out["B_raw"] = B["raw"]
    out["parts_ff"] = censored_composite_parts_free_form(par, days=days, by_day=True, **lv["parts_ff"])
    out["parts_mt"] = censored_composite_parts_moments(par, days=days, raw=True, **lv["parts_mt"])
    return out


CENSORED_LADDER = [                                     # each level finer in every setting
    dict(base_ff=dict(h=0.02, n_nodes=8, n_above=8), base_mt=dict(h=0.02, n_grid=48, n_band=30),
         B=dict(h=0.02, n_nodes=8, n_above=8, n_grid=40, n_band=20, n_cgrid=40),
         parts_ff=dict(h=0.02, n_nodes=8, n_r=12, n_theta=16),
         parts_mt=dict(h=0.02, n_grid=40, n_band=20, n_rnodes=48, n_rband=20, n_theta=16)),
    dict(base_ff=dict(h=0.01, n_nodes=12, n_above=12), base_mt=dict(h=0.01, n_grid=64, n_band=60),
         B=dict(h=0.01, n_nodes=12, n_above=12, n_grid=64, n_band=40, n_cgrid=64),
         parts_ff=dict(h=0.01, n_nodes=12, n_r=16, n_theta=24),
         parts_mt=dict(h=0.01, n_grid=80, n_band=40, n_rnodes=96, n_rband=40, n_theta=24)),
]


def _add_cov(accs):
    tot = {}
    for a in accs:
        for k, v in a.items():
            t = tot.setdefault(k, {"num": 0.0, "den": 0.0, "cov": 0.0})
            t["num"] += v["num"]
            t["den"] += v["den"]
            t["cov"] = t["cov"] + v["cov"]
    return tot


def censored_ladder(gauge: str, levels=CENSORED_LADDER, workers: int = 1, days=None, log=print,
                    skip_base: bool = False, moments_only: bool = False) -> dict:
    """Every censored answer of the basin's base set and sets with the composite, on every calendar day (so the
    average over the year is exact), at each level of the ladder, the days split among `workers` processes."""
    import time
    from concurrent.futures import ProcessPoolExecutor
    days = np.arange(N_DAYS) if days is None else np.asarray(days)
    chunks = [days[i::workers] for i in range(workers) if len(days[i::workers])]
    par = basin(gauge)
    rows = []
    for lv in levels:
        t = time.time()
        with ProcessPoolExecutor(len(chunks)) as ex:
            parts = list(ex.map(_censored_chunk, [(gauge, list(map(int, c)), lv, skip_base, moments_only)
                                                  for c in chunks]))
        res = {"free_form": {}, "nonlinear": {}, "linear": {}}
        if moments_only:
            base = _moment_answers(_combine([pt["mt"] for pt in parts]), None)
            for j in base["nonlinear"]:
                res["nonlinear"][("base", j)] = base["nonlinear"][j]
                res["linear"][("base", j)] = base["linear"][j]
            for b, v in _add_cov([pt["B_raw"] for pt in parts]).items():
                res["nonlinear"][(f"B for {b}", "B")] = float(v["num"] / v["den"])
                res["linear"][(f"B for {b}", "B")] = _partial_r2(v["cov"], 0, 1, [2, 3, 4, 5])
            rows.append(res)
            print(f"level {len(rows)}: {time.time() - t:.0f} s", flush=True)
            continue
        mean_by_day = lambda key, sub: {k: float(np.mean(sum((pt[key][k] for pt in parts), [])))
                                        for k in parts[0][key]}
        for j, v in (mean_by_day("ff", None).items() if not skip_base else []):
            res["free_form"][("base", j)] = v
        for k, v in mean_by_day("B_ff", None).items():
            res["free_form"][(k, "B")] = v
        for k, v in mean_by_day("parts_ff", None).items():
            res["free_form"][k] = v
        base = _moment_answers(_combine([pt["mt"] for pt in parts]), None) if not skip_base else \
            {"nonlinear": {}, "linear": {}}
        for j in base["nonlinear"]:
            res["nonlinear"][("base", j)] = base["nonlinear"][j]
            res["linear"][("base", j)] = base["linear"][j]
        Bacc = _add_cov([pt["B_raw"] for pt in parts])
        for b, v in Bacc.items():
            res["nonlinear"][(f"B for {b}", "B")] = float(v["num"] / v["den"])
            res["linear"][(f"B for {b}", "B")] = _partial_r2(v["cov"], 0, 1, [2, 3, 4, 5])
        Pacc = _add_cov([pt["parts_mt"] for pt in parts])
        for (b, a), v in Pacc.items():
            res["nonlinear"][(f"B for {b}", a)] = float(v["num"] / v["den"])
            res["linear"][(f"B for {b}", a)] = _partial_r2(v["cov"], 0, 1, [2, 3, 4, 5])
        rows.append(res)
        log(f"level {len(rows)}: {time.time() - t:.0f} s", flush=True) if log is print else log(len(rows))
    summary = {}
    for tier in ("free_form", "nonlinear", "linear"):
        for k in rows[0][tier]:
            v = [r[tier][k] for r in rows]
            summary[f"{tier}:{k[0]}:{k[1]}"] = {"values": v,
                                                "last_difference": abs(v[-1] - v[-2]) if len(v) > 1 else None}
    thr = censoring_thresholds(par, _Lattices(par, 0.02))
    thr["B"] = censoring_threshold_B(par, _Lattices(par, 0.02))
    return {"gauge": gauge, "levels": levels, "thresholds": thr, "answers": summary}


# ------------------------------------------------------------------ censoring, the composite in each set
#
# In the set with B in place of specialist b, the composite is censored and the other members are not. Given S_a and
# S_c, B and S_b determine each other, and B <= t_B exactly when rho + Y_b <= sqrt(3 tau_B^2 - (rho + Y_a)^2 -
# (rho + Y_c)^2), tau_B = t_B / s. So the censored composite is S_b censored at a threshold that depends on S_a and S_c,
# and every tier's answer is the base set's with that threshold at each value of the other two members. t_B is the
# 0.9 quantile of B's distribution pooled over the days, from the distribution of sum_k (rho + Y_k)^2 on each day.

def censoring_threshold_B(par, L: _Lattices, q: float = CENSORING_QUANTILE, dq: float = 0.01,
                          q_max: float = 400.0) -> float:
    """t_B: the q quantile of B = s sqrt(sum_k (rho + Y_k)^2 / 3), pooled over the calendar days. The distribution
    of the sum of squares on each day is the threefold convolution of (rho + Y)^2's on a grid of step dq (mass above
    q_max, far beyond the quantile, is kept in the last cell)."""
    x, w = 0.5 * (L.ys[1:] + L.ys[:-1]), np.diff(L.Fy)
    edges = np.arange(0.0, q_max + dq, dq)
    cdfs = []
    for d in range(N_DAYS):
        rho = par["m"][d] / par["s"][d]
        qq = np.minimum((rho + x) ** 2, q_max - dq / 2)
        g = np.bincount(np.floor(qq / dq).astype(int), weights=w, minlength=edges.size - 1)[:edges.size - 1]
        g3 = np.clip(fftconvolve(fftconvolve(g, g), g), 0.0, None)
        cdfs.append(np.cumsum(g3))                   # P(sum <= (k + 1) dq) up to the cells' discretization
    cdfs = np.array(cdfs)
    grid3 = dq * (np.arange(cdfs.shape[1]) + 1.5)    # three cells' offsets: a sum's value lies within 3 dq / 2
    s = par["s"]

    def P(t):
        return float(np.mean([np.interp(3 * (t / s[d]) ** 2, grid3, cdfs[d]) for d in range(N_DAYS)]))

    lo, hi = 1e-9, float(np.max(s)) * np.sqrt(q_max)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if P(mid) < q else (lo, mid)
    return 0.5 * (lo + hi)


def censored_composite_B(par, h: float = 0.02, n_nodes: int = 8, n_above: int = 8, n_grid: int = 48,
                         n_band: int = 30, n_cgrid: int = 48, n_days: int = 12, group: int = 8,
                         du_frac: float = 1 / 12, quantile: float = CENSORING_QUANTILE, censored_mean: bool = True,
                         days=None, tiers=("free_form", "nonlinear", "linear")) -> dict:
    """{tier: {set: contribution of the censored B}} for each set with B in place of a specialist, given the set's
    other members uncensored and the time of year; defined as in censored_base, with B's own threshold."""
    import itertools
    _require_no_floor(par)
    L = _Lattices(par, h)
    C = _Censored(par, L)
    comps = L.comps
    sd = par["obs_sd"] / 2.0
    du = sd * du_frac
    thr = censoring_thresholds(par, L, quantile)
    tB = censoring_threshold_B(par, L, quantile)
    days = _days(n_days) if days is None else np.asarray(days)
    y_lo = L.ys[int(np.searchsorted(L.Fy, 1e-14))]
    prior = {c: (L.lat[c][1], L.lat[c][2]) for c in comps}
    out = {t: {} for t in tiers}
    out["thresholds"] = dict(thr, B=tB)
    if "free_form" in tiers:
        post, yv = {}, {}
        for c in comps:
            wq, nodes_, _ = C.above_nodes(c, None, n_nodes)
            post[c] = (wq, [(None, q, v) for _, q, v in nodes_])
            yv[c] = np.array([y for y, _, _ in nodes_])
        for b in comps:
            a, c = [x for x in comps if x != b]
            vals = []
            for d in days:
                m, s_ = par["m"][d], par["s"][d]
                rho, cut, tauB = m / s_, np.log(thr["O"] / s_), tB / s_
                H0 = H1 = 0.0
                for (ia, (wa_, pa_)), (ic, (wc_, pc_)) in itertools.product(enumerate(zip(*post[a])),
                                                                         enumerate(zip(*post[c]))):
                    wt = wa_ * wc_
                    base = [pa_, pc_]
                    q0, v0 = _sum_mixture(base + [(None, *prior[b])])
                    H0 += wt * _mixed_entropy_log(q0, rho + v0, sd, du, cut)
                    arg = 3 * tauB ** 2 - (rho + yv[a][ia]) ** 2 - (rho + yv[c][ic]) ** 2
                    cB = np.sqrt(arg) - rho if arg > (rho + y_lo) ** 2 else None
                    if cB is not None:
                        bl = C.below(b, cB)
                        if bl is not None:
                            q1, v1 = _sum_mixture(base + [(None, *bl)])
                            H1 += wt * L.FY_exact(cB) * _mixed_entropy_log(q1, rho + v1, sd, du, cut)
                    wk, nodes_, _ = C.above_nodes(b, cB, n_above)
                    for w_, (_, qk, vk) in zip(wk, nodes_):
                        q1, v1 = _sum_mixture(base + [(None, qk, vk)])
                        H1 += wt * w_ * _mixed_entropy_log(q1, rho + v1, sd, du, cut)
                vals.append(H0 - H1)
            out["free_form"][f"B for {b}"] = float(np.mean(vals))
            out.setdefault("free_form_by_day", {})[f"B for {b}"] = list(map(float, vals))
    if "nonlinear" in tiers or "linear" in tiers:
        x_f, w_f = C._measure()
        xc, wc = _coarse(x_f, w_f, group)
        nodes = _grid_nodes(L, n_grid)
        if n_band:
            cs = np.concatenate([(thr["S"] - par["m"]) / par["s"], (thr["O"] - par["m"]) / par["s"]])
            band = np.linspace(cs.min() - 0.3, cs.max() + 0.3, n_band)
            nodes = np.unique(np.clip(np.concatenate([nodes, band]), nodes[0], nodes[-1]))
        I = _interp_matrix(nodes, xc)
        EY, EY2 = float(w_f @ x_f), float(w_f @ x_f ** 2)
        G = {c: [_place(*L.posterior(c, y), h) for y in nodes] for c in comps}
        P = {c: _place(*prior[c], h) for c in comps}
        lo, hi = _sum_range(L, h)
        n_abs = np.arange(lo, hi + 1)
        acc = {b: {"num": 0.0, "den": 0.0, "cov": np.zeros((6, 6))} for b in comps}
        for d in days:
            m, s_ = par["m"][d], par["s"][d]
            rho, tau, tauB = m / s_, thr["O"] / s_, tB / s_
            A = np.maximum(rho + n_abs * h, 1e-300)
            za = (np.log(tau / A) + sd * sd / 2) / sd
            phi = tau * norm.cdf(za) + A * norm.cdf(sd - za)
            EO, EO2 = _censored_moments(w_f, x_f, rho, tau, sd)

            def Phi(o, g):
                return o, np.correlate(phi, g, mode="valid")

            def Mv(oab, gab, Pk):
                ok, cor = Pk
                st = oab + ok - lo
                assert st >= 0, 'lattice range too small'
                return float(gab @ cor[st:st + gab.size])

            c_max = np.sqrt(max(3 * tauB ** 2 - 2 * (rho + y_lo) ** 2, 0.0)) - rho
            cgrid = np.linspace(y_lo, max(c_max, y_lo + 1e-6), n_cgrid)
            for b in comps:
                a, c = [x for x in comps if x != b]
                Pb_prior = Phi(*P[b])
                Pnode = [Phi(*g) for g in G[b]]
                Pc_point = [Phi(*_place(*L.posterior(b, cv), h)) for cv in cgrid]
                Pc_below = []
                for cv in cgrid:
                    bl = C.below(b, cv)
                    Pc_below.append(Phi(*_place(*bl, h)) if bl is not None else None)
                Fc_grid = np.array([L.FY_exact(cv) for cv in cgrid])
                shape = (len(nodes), len(nodes))
                M0, D, gC, kCO, vCC = (np.zeros(shape) for _ in range(5))
                for ia, (oa, ga) in enumerate(G[a]):
                    for ic, (oc, gc) in enumerate(G[c]):
                        gac = np.convolve(ga, gc)
                        oac = oa + oc
                        m0 = Mv(oac, gac, Pb_prior)
                        M0[ia, ic] = m0
                        ra, rc = rho + nodes[ia], rho + nodes[ic]
                        arg = 3 * tauB ** 2 - ra ** 2 - rc ** 2
                        cB = np.sqrt(arg) - rho if arg > (rho + y_lo) ** 2 else None
                        if cB is not None:
                            Fb = float(np.interp(cB, cgrid, Fc_grid))
                            mb = np.array([Mv(oac, gac, pk) if pk is not None else m0 for pk in Pc_below])
                            Mb = float(np.interp(cB, cgrid, mb))
                            mc = float(np.interp(cB, cgrid, [Mv(oac, gac, pk) for pk in Pc_point]))
                            up = np.concatenate([[cB], nodes[nodes > cB]])
                            mup = np.concatenate([[mc], [Mv(oac, gac, Pnode[k]) for k in np.flatnonzero(nodes > cB)]])
                        else:
                            Fb, Mb, up = 0.0, 0.0, nodes
                            mup = np.array([Mv(oac, gac, pk) for pk in Pnode])
                        xa, wa_ = _above(L.ys, L.Fy, up[0], group)        # Y's masses above the threshold
                        m1 = _interp_matrix(up, xa) @ mup
                        Bv = np.sqrt((ra ** 2 + (rho + xa) ** 2 + rc ** 2) / 3)   # B / s above the threshold
                        D[ia, ic] = float(wa_ @ (m1 - m0) ** 2) + Fb * (Mb - m0) ** 2
                        g_c = Fb * tauB + float(wa_ @ Bv)
                        gC[ia, ic] = g_c
                        kCO[ia, ic] = Fb * tauB * Mb + float(wa_ @ (Bv * m1)) - g_c * m0
                        vCC[ia, ic] = Fb * tauB ** 2 + float(wa_ @ Bv ** 2) - g_c ** 2
                F0, FC = I @ M0 @ I.T, I @ gC @ I.T
                E = lambda F: float(wc @ F @ wc)
                EM0, EM0sq, EC = E(F0), E(F0 ** 2), E(FC)
                acc[b]["num"] += s_ * s_ * E(I @ D @ I.T)
                acc[b]["den"] += s_ * s_ * (EO2 - EM0sq)
                EYa = lambda F: float((wc * xc) @ F @ wc)
                EYc = lambda F: float(wc @ F @ (wc * xc))
                # within-day covariances of (O*, C*, Y_a, Y_c, g_O, g_C), in units of s
                V = np.zeros((6, 6))
                V[0, 0] = EO2 - EO ** 2
                V[1, 1] = E(I @ vCC @ I.T) + E(FC ** 2) - EC ** 2
                V[0, 1] = E(I @ kCO @ I.T) + E(F0 * FC) - EO * EC
                V[2, 2] = V[3, 3] = EY2 - EY ** 2
                V[4, 4] = EM0sq - EM0 ** 2
                V[5, 5] = E(FC ** 2) - EC ** 2
                V[4, 5] = E(F0 * FC) - EM0 * EC
                V[2, 4], V[3, 4] = EYa(F0) - EY * EM0, EYc(F0) - EY * EM0
                V[2, 5], V[3, 5] = EYa(FC) - EY * EC, EYc(FC) - EY * EC
                V[0, 2], V[0, 3], V[0, 4], V[0, 5] = V[2, 4], V[3, 4], V[4, 4], V[4, 5]
                V[1, 2], V[1, 3], V[1, 4], V[1, 5] = V[2, 5], V[3, 5], V[4, 5], V[5, 5]
                V = np.triu(V) + np.triu(V, 1).T
                acc[b]["cov"] += s_ * s_ * V
        for b in comps:
            if "nonlinear" in tiers:
                out["nonlinear"][f"B for {b}"] = float(acc[b]["num"] / acc[b]["den"])
            if "linear" in tiers:
                given = [2, 3, 4, 5] if censored_mean else [2, 3]
                out["linear"][f"B for {b}"] = _partial_r2(acc[b]["cov"], 0, 1, given)
        out["raw"] = acc
    return out


# ------------------------------------------------------------------ censoring, a part given the composite
#
# In the set with B in place of specialist b, the part a is censored, and B and the part c are not. Given B and S_c,
# R^2 = (rho + Y_a)^2 + (rho + Y_b)^2 is known, so (Y_a, Y_b) lies on an arc. The censored part above its threshold
# fixes the point on the arc; at its threshold it says only that the point lies on the arc's part with Y_a <= c_S.
# Along the arc, Y_a's density given R is proportional to f(Y_a) f(Y_b) R / (rho + Y_b) (the change of variables from
# (Y_a, Y_b) to (Y_a, R)). Y's density is unbounded at its lower bound, which the arc reaches at its ends, so each
# half of the arc is integrated on the probability scale of the coordinate that is the smaller there (as in
# _arc_mixture), over the part of the arc that the condition on Y_a leaves.

def _arc_points(L: _Lattices, rho, r, n, ya_lo=-np.inf, ya_hi=np.inf):
    """[(Y_a, Y_b, weight)] on the arc of radius r, restricted to ya_lo <= Y_a <= ya_hi, with weights that sum to
    the restricted part's probability given R = r (the full arc's weights sum to one)."""
    c0 = rho + L.ys[int(np.searchsorted(L.Fy, 1e-15))]
    y_lo = c0 - rho
    mid = r / np.sqrt(2) - rho
    if r <= np.sqrt(2) * c0:
        return [(mid, mid, 1.0)] if ya_lo <= mid <= ya_hi else []
    other = lambda y: np.sqrt(np.maximum(r * r - (rho + y) ** 2, 0.0)) - rho
    u, w = _gl01(n)

    def half(lo, hi):
        """The half where the variable coordinate y (the smaller) runs over [lo, hi], below mid: nodes on its
        probability scale, weight f(other) r / (rho + other)."""
        if hi <= lo:
            return []
        Flo, Fhi = L.FY(lo), L.FY(hi)
        if Fhi <= Flo:
            return []
        v = Flo + (Fhi - Flo) * u
        y = np.interp(v, L.Fy, L.ys)
        yo = other(y)
        wt = w * (Fhi - Flo) * L.fY(yo) * r / np.maximum(rho + yo, 1e-300)
        return list(zip(y, yo, wt))

    full = half(y_lo, mid)
    total = 2 * sum(t for _, _, t in full)
    if total <= 0:
        return [(mid, mid, 1.0)] if ya_lo <= mid <= ya_hi else []
    pts = []
    # the half where Y_a is the smaller: Y_a in [max(y_lo, ya_lo), min(mid, ya_hi)]
    for ya, yb, t in half(max(y_lo, ya_lo), min(mid, ya_hi)):
        pts.append((ya, yb, t / total))
    # the half where Y_b is the smaller: Y_a = other(Y_b) in [ya_lo, ya_hi] means Y_b in [other(ya_hi), other(ya_lo)]
    yb_lo = y_lo if ya_hi >= other(y_lo) else other(ya_hi)
    yb_hi = mid if ya_lo <= mid else (other(ya_lo) if ya_lo < other(y_lo) else y_lo)
    for yb, ya, t in half(max(y_lo, yb_lo), min(mid, yb_hi)):
        pts.append((ya, yb, t / total))
    return pts


def _arc_mix(L, a, b, pts):
    """The distribution of X_a + X_b over arc points: atoms (q, v) of the weighted mixture (weights normalized), and
    the total weight."""
    tot = sum(t for _, _, t in pts)
    qs, vs = [], []
    for ya, yb, t in pts:
        if t <= 0:
            continue
        qa, va = L.posterior(a, ya)
        qb, vb = L.posterior(b, yb)
        qs.append(np.outer(qa, qb).ravel() * (t / tot))
        vs.append((va[:, None] + vb[None, :]).ravel())
    return np.concatenate(qs), np.concatenate(vs), tot


def censored_composite_parts_free_form(par, h: float = 0.02, n_nodes: int = 8, n_r: int = 12, n_theta: int = 16,
                                       n_days: int = 12, du_frac: float = 1 / 12,
                                       quantile: float = CENSORING_QUANTILE, days=None, by_day: bool = False) -> dict:
    """{(set, part): I(O*; S_a* | B, S_c, d)} in nats, for each set with B in place of b and each part a of it,
    given B and the other part c uncensored and the time of year: H(O* | S_c, R) - H(O* | S_c, R, S_a*), where the
    second term is the probability that S_a is at its threshold given R times the entropy given the restricted arc,
    plus the entropy given all three specialists over the part of the space with S_a above it."""
    import itertools
    _require_no_floor(par)
    L = _Lattices(par, h)
    C = _Censored(par, L)
    comps = L.comps
    sd = par["obs_sd"] / 2.0
    du = sd * du_frac
    thr = censoring_thresholds(par, L, quantile)
    days = _days(n_days) if days is None else np.asarray(days)
    post = {}
    for c in comps:
        wq, nodes_, _ = C.above_nodes(c, None, n_nodes)
        post[c] = (wq, [(y, q, v) for y, q, v in nodes_])
    out = {}
    for b in comps:
        for a in comps:
            if a == b:
                continue
            c = next(x for x in comps if x not in (a, b))
            vals = []
            for d in days:
                m, s_ = par["m"][d], par["s"][d]
                rho, cut = m / s_, np.log(thr["O"] / s_)
                c_S = (thr["S"] - m) / s_
                rs, wr = _r_quantiles(L, rho, n_r)
                H0 = H1b = 0.0
                for r, w_r in zip(rs, wr):
                    full = _arc_points(L, rho, r, n_theta)
                    qf, vf, _ = _arc_mix(L, a, b, full)
                    below = _arc_points(L, rho, r, n_theta, ya_hi=c_S)
                    qb_, vb_, Pb = _arc_mix(L, a, b, below) if below else (None, None, 0.0)
                    for w_c, (_, qc, vc) in zip(*post[c]):
                        q0, v0 = _sum_mixture([(None, *_place_back(qf, vf, h)), (None, qc, vc)])
                        H0 += w_r * w_c * _mixed_entropy_log(q0, rho + v0, sd, du, cut)
                        if Pb > 0:
                            q1, v1 = _sum_mixture([(None, *_place_back(qb_, vb_, h)), (None, qc, vc)])
                            H1b += w_r * w_c * Pb * _mixed_entropy_log(q1, rho + v1, sd, du, cut)
                # S_a above its threshold: the entropy given all three specialists
                wa, above, _ = C.above_nodes(a, c_S, n_nodes)
                H1a = 0.0
                for (w_a, (_, qa, va)), (w_b, (_, qb, vb)), (w_c, (_, qc, vc)) in itertools.product(
                        zip(wa, above), zip(*post[b]), zip(*post[c])):
                    q1, v1 = _sum_mixture([(None, qa, va), (None, qb, vb), (None, qc, vc)])
                    H1a += w_a * w_b * w_c * _mixed_entropy_log(q1, rho + v1, sd, du, cut)
                vals.append(H0 - H1b - H1a)
            out[(f"B for {b}", a)] = list(map(float, vals)) if by_day else float(np.mean(vals))
    return out


def _place_back(q, v, h):
    """Atoms (q, v) as a lattice of width h with each cell's mean (for _sum_mixture): linear sharing keeps the mean
    of the whole, and each cell's mean is its own centre."""
    o, g = _place(q, v, h)
    return g, h * (o + np.arange(g.size))


def _r_measure(L: _Lattices, rho, xc, wc, n_r: int = 600):
    """R's distribution on one day, R = sqrt((rho + Y_a)^2 + (rho + Y_b)^2), Y_a and Y_b independent with Y's masses
    (xc, wc): every pair of masses, grouped into n_r bins of equal probability, each bin's mass at its mean. Returns
    the bins' means and masses, and R's distribution function on a grid (for placing interpolation nodes)."""
    s_ = rho + xc
    R = np.sqrt(s_[:, None] ** 2 + s_[None, :] ** 2).ravel()
    W = np.outer(wc, wc).ravel()
    order = np.argsort(R)
    R, W = R[order], W[order]
    F = np.cumsum(W)
    # bins of equal probability, split further at equal steps of log R so that the sparse tail's bins stay narrow
    edges = np.union1d(np.searchsorted(F, np.linspace(0, F[-1], n_r + 1)[1:-1]),
                       np.searchsorted(R, np.exp(np.linspace(np.log(R[0]), np.log(R[-1]), n_r + 1)[1:-1])))
    edges = edges[(edges > 0) & (edges < R.size)]
    k = np.zeros(R.size, int)
    k[edges] = 1
    k = np.cumsum(k)
    mass = np.bincount(k, weights=W)
    mean = np.bincount(k, weights=W * R) / np.where(mass > 0, mass, 1)
    keep = mass > 0
    return mean[keep], mass[keep], (R, F)


def censored_composite_parts_moments(par, h: float = 0.02, n_grid: int = 40, n_band: int = 20, n_rnodes: int = 40,
                                     n_rband: int = 20, n_theta: int = 16, n_days: int = 12, group: int = 8,
                                     quantile: float = CENSORING_QUANTILE, censored_mean: bool = True,
                                     days=None, raw: bool = False):
    """{'nonlinear': {(set, part): share}, 'linear': {(set, part): squared partial correlation}} for each set with
    B in place of b and each part a of it, censored, given B and the other part uncensored and the time of year,
    defined as in censored_base, by product integration over R (from the two parts on the arc) and the other part's
    values. The linear tier's conditioning set is B, S_c, the time of year and the true censored means E[O* | B, S_c,
    d] and E[S_a* | B, S_c, d]."""
    _require_no_floor(par)
    L = _Lattices(par, h)
    C = _Censored(par, L)
    comps = L.comps
    sd = par["obs_sd"] / 2.0
    thr = censoring_thresholds(par, L, quantile)
    days = _days(n_days) if days is None else np.asarray(days)
    x_f, w_f = C._measure()
    xc, wc = _coarse(x_f, w_f, group)
    ynodes = _grid_nodes(L, n_grid)
    cs_all = (thr["S"] - par["m"]) / par["s"]
    if n_band:
        co = np.concatenate([cs_all, (thr["O"] - par["m"]) / par["s"]])
        ynodes = np.unique(np.clip(np.concatenate([ynodes, np.linspace(co.min() - 0.3, co.max() + 0.3, n_band)]),
                                   ynodes[0], ynodes[-1]))
    Iy = _interp_matrix(ynodes, xc)
    EY, EY2 = float(wc @ xc), float(wc @ xc ** 2)
    Gc = {c: [_place(*L.posterior(c, y), h) for y in ynodes] for c in comps}
    lo, hi = _sum_range(L, h)
    n_abs = np.arange(lo, hi + 1)
    pairs = [(b, a) for b in comps for a in comps if a != b]
    acc = {k: {"num": 0.0, "den": 0.0, "cov": np.zeros((6, 6))} for k in pairs}
    for d in days:
        m, s_ = par["m"][d], par["s"][d]
        rho, tau = m / s_, thr["O"] / s_
        c_S = (thr["S"] - m) / s_
        A = np.maximum(rho + n_abs * h, 1e-300)
        za = (np.log(tau / A) + sd * sd / 2) / sd
        phi = tau * norm.cdf(za) + A * norm.cdf(sd - za)
        EO, EO2 = _censored_moments(w_f, x_f, rho, tau, sd)
        rm, rw, (rgrid, rF) = _r_measure(L, rho, xc, wc)
        z = np.linspace(-6.0, 6.5, n_rnodes)
        rnodes = np.interp(norm.cdf(z), rF, rgrid)
        if n_rband:
            rnodes = np.concatenate([rnodes, np.linspace(rho + c_S - 0.3, np.sqrt(2) * (rho + c_S) + 0.3, n_rband)])
        rnodes = np.unique(np.clip(rnodes, rm[0], rm[-1]))
        Ir = _interp_matrix(rnodes, rm)
        Bm = np.sqrt((rm[:, None] ** 2 + (rho + xc[None, :]) ** 2) / 3)     # B / s at the (R, S_c) masses
        W2 = np.outer(rw, wc)
        PhiC = {c: [(o, np.correlate(phi, g, mode="valid")) for o, g in Gc[c]] for c in comps}

        def dot(o_ab, g_ab, P):
            ok, cor = P
            st = o_ab + ok - lo
            assert st >= 0, 'lattice range too small'
            return float(g_ab @ cor[st:st + g_ab.size])

        def lattice_mix(a, b, pts):
            """Each arc point's X_a + X_b on the lattice (offset, array), and its weight."""
            res = []
            for ya, yb, t in pts:
                oa, ga = _place(*L.posterior(a, ya), h)
                ob, gb = _place(*L.posterior(b, yb), h)
                res.append((oa + ob, np.convolve(ga, gb), t, ya))
            return res

        def combine(items):
            tot = sum(t for _, _, t, _ in items)
            o = min(i[0] for i in items)
            n = max(i[0] + i[1].size for i in items) - o
            g = np.zeros(n)
            for oi, gi, t, _ in items:
                g[oi - o:oi - o + gi.size] += gi * (t / tot)
            return o, g, tot

        for b, a in pairs:
            c = next(x for x in comps if x not in (a, b))
            shape = (len(rnodes), len(ynodes))
            M0, D, gC, kCO, vCC = (np.zeros(shape) for _ in range(5))
            for ir, r in enumerate(rnodes):
                full = lattice_mix(a, b, _arc_points(L, rho, r, n_theta))
                of, gf, _ = combine(full)
                bl = [it for it in full if it[3] <= c_S]
                below_pts = lattice_mix(a, b, _arc_points(L, rho, r, n_theta, ya_hi=c_S))
                above_pts = lattice_mix(a, b, _arc_points(L, rho, r, n_theta, ya_lo=c_S))
                Pb = sum(t for _, _, t, _ in below_pts)
                if Pb > 0:
                    ob_, gb_, _ = combine(below_pts)
                ta = sum(t for _, _, t, _ in above_pts)
                scale = (1 - Pb) / ta if ta > 0 else 0.0            # the restricted weights sum to 1 - Pb exactly
                for iy in range(len(ynodes)):
                    P = PhiC[c][iy]
                    m0 = dot(of, gf, P)
                    mb = dot(ob_, gb_, P) if Pb > 0 else 0.0
                    mk = np.array([dot(o, g, P) for o, g, _, _ in above_pts])
                    wk = np.array([t for _, _, t, _ in above_pts]) * scale
                    yk = np.array([ya for _, _, _, ya in above_pts])
                    M0[ir, iy] = m0
                    D[ir, iy] = Pb * (mb - m0) ** 2 + float(wk @ (mk - m0) ** 2)
                    g_c = Pb * (rho + c_S) + float(wk @ (rho + yk))
                    gC[ir, iy] = g_c
                    kCO[ir, iy] = Pb * (rho + c_S) * mb + float(wk @ ((rho + yk) * mk)) - g_c * m0
                    vCC[ir, iy] = Pb * (rho + c_S) ** 2 + float(wk @ (rho + yk) ** 2) - g_c ** 2
            F = lambda X: Ir @ X @ Iy.T
            E = lambda X: float(np.sum(W2 * X))
            F0, FC = F(M0), F(gC)
            EM0, EM0sq, EC = E(F0), E(F0 ** 2), E(FC)
            k = (b, a)
            acc[k]["num"] += s_ * s_ * E(F(D))
            acc[k]["den"] += s_ * s_ * (EO2 - EM0sq)
            Yc = np.broadcast_to(xc[None, :], W2.shape)
            EB, EB2 = E(Bm), E(Bm ** 2)
            cov = lambda X, Y, mx, my: E(X * Y) - mx * my
            V = np.zeros((6, 6))                     # O*, C*, B, Y_c, g_O, g_C
            V[0, 0] = EO2 - EO ** 2
            V[1, 1] = E(F(vCC)) + E(FC ** 2) - EC ** 2
            V[0, 1] = E(F(kCO)) + E(F0 * FC) - EO * EC
            V[2, 2], V[3, 3] = EB2 - EB ** 2, EY2 - EY ** 2
            V[2, 3] = cov(Bm, Yc, EB, EY)
            V[4, 4], V[5, 5], V[4, 5] = EM0sq - EM0 ** 2, E(FC ** 2) - EC ** 2, cov(F0, FC, EM0, EC)
            V[2, 4], V[3, 4] = cov(Bm, F0, EB, EM0), cov(Yc, F0, EY, EM0)
            V[2, 5], V[3, 5] = cov(Bm, FC, EB, EC), cov(Yc, FC, EY, EC)
            V[0, 2], V[0, 3], V[0, 4], V[0, 5] = V[2, 4], V[3, 4], V[4, 4], V[4, 5]
            V[1, 2], V[1, 3], V[1, 4], V[1, 5] = V[2, 5], V[3, 5], V[4, 5], V[5, 5]
            acc[k]["cov"] += s_ * s_ * (np.triu(V) + np.triu(V, 1).T)
    if raw:
        return acc
    out = {"nonlinear": {}, "linear": {}, "thresholds": thr}
    for b, a in pairs:
        key = (f"B for {b}", a)
        out["nonlinear"][key] = float(acc[(b, a)]["num"] / acc[(b, a)]["den"])
        out["linear"][key] = _partial_r2(acc[(b, a)]["cov"], 0, 1, [2, 3, 4, 5] if censored_mean else [2, 3])
    return out


# ------------------------------------------------------------------ one informative formulation
#
# The structure's only member is the interflow specialist S_i (fs_structures). Its contribution in each tier is given
# the time of year alone: free-form I(O; S_i | d); nonlinear, the share of O's within-day variation that E[O | S_i, d]
# explains; linear, the squared correlation of O and S_i given the calendar day. Under censoring, O* and S_i* replace
# O and S_i. All from the construction's distributions.

def one_informative(par, h: float = 0.02, n_nodes: int = 16, n_above: int = 16, n_days: int = 24,
                    du_frac: float = 1 / 12, censored: bool = False, quantile: float = CENSORING_QUANTILE,
                    member: str = "inter", days=None, raw: bool = False) -> dict:
    """{'free_form', 'nonlinear', 'linear'}: the one-informative member's contribution given the time of year (raw:
    the days' free-form values and sums, to combine with other sets of days)."""
    _require_no_floor(par)
    L = _Lattices(par, h)
    C = _Censored(par, L)
    comps = L.comps
    sd = par["obs_sd"] / 2.0
    du = sd * du_frac
    days = _days(n_days) if days is None else np.asarray(days)
    thr = censoring_thresholds(par, L, quantile) if censored else {"O": 1e-12, "S": -np.inf}
    x_f, w_f = C._measure()
    prior = [(None, L.lat[c][1], L.lat[c][2]) for c in comps if c != member]
    q_r, v_r = _sum_mixture(prior)                        # the other components' sum: their priors
    ff, num, den, cov, vO, vC = [], 0.0, 0.0, 0.0, 0.0, 0.0
    for d in days:
        m, s_ = par["m"][d], par["s"][d]
        rho = m / s_
        tau = thr["O"] / s_
        cut = np.log(tau) if censored else -np.inf
        c_S = (thr["S"] - m) / s_ if censored else -np.inf
        ent = (lambda q, v: _mixed_entropy_log(q, rho + v, sd, du, cut)) if censored else \
            (lambda q, v: _entropy_log(q, rho + v, sd, du))
        q0, v0 = _sum_mixture([(None, L.lat[member][1], L.lat[member][2]), (None, q_r, v_r)])
        H0 = ent(q0, v0)
        EO, EO2 = _censored_moments(w_f, x_f, rho, tau, sd)
        H1 = M1sq = ECO = 0.0
        Fc = L.FY_exact(c_S) if censored and c_S > L.ys[0] else 0.0
        if Fc > 0:
            bl = C.below(member, c_S)
            q1, v1 = _sum_mixture([(None, *bl), (None, q_r, v_r)])
            H1 += Fc * ent(q1, v1)
            g, _ = _censored_moments(q1, v1, rho, tau, sd)
            M1sq += Fc * (g - EO) ** 2
            ECO += Fc * (rho + c_S) * g
        wa, above, _ = C.above_nodes(member, c_S if Fc > 0 else None, n_above, 3.0)
        for w_, (y, qa, va) in zip(wa, above):
            q1, v1 = _sum_mixture([(None, qa, va), (None, q_r, v_r)])
            H1 += w_ * ent(q1, v1)
            g, _ = _censored_moments(q1, v1, rho, tau, sd)
            M1sq += w_ * (g - EO) ** 2
            ECO += w_ * (rho + y) * g
        # the member's own moments, exactly from Y's masses
        cstar = np.maximum(rho + x_f, rho + c_S) if censored else rho + x_f
        EC, EC2 = float(w_f @ cstar), float(w_f @ cstar ** 2)
        ff.append(H0 - H1)
        num += s_ * s_ * M1sq
        den += s_ * s_ * (EO2 - EO ** 2)
        cov += s_ * s_ * (ECO - EC * EO)
        vO += s_ * s_ * (EO2 - EO ** 2)
        vC += s_ * s_ * (EC2 - EC ** 2)
    if raw:
        return {"ff": list(map(float, ff)), "num": num, "den": den, "cov": cov, "vO": vO, "vC": vC}
    return {"free_form": float(np.mean(ff)), "nonlinear": float(num / den), "linear": float(cov ** 2 / (vO * vC))}


# ------------------------------------------------------------------ fractional members
#
# Each fractional member is its component plus its own additive error (fs_structures): C_j = s (X_j + sigma_j eps_j),
# eps_j a unit Gaussian series independent of everything else, sigma_j = sqrt(w_j (1 / r_j^2 - 1)) from the member's
# correlation r_j with its component (setup/fs_sizes.csv, fractional_rho). The members are independent, and each
# carries one component, so the posterior of X_j given C_j is proportional to P(X_j in cell) phi((y - x) / sigma_j),
# exactly, and the other components enter through their priors.

FS_SIZES = os.path.join(os.path.dirname(__file__), "data", "fs_sizes.csv")


def load_fs_sizes(path: str | None, gauge: str) -> dict:
    """{'fractional_rho': {c: r}, 'shared_rho': {c: r}} for the basin, from fs_sizes.csv (default: the repository's
    copy, validation/synthetic/data/fs_sizes.csv)."""
    path = path or FS_SIZES
    import json
    import pandas as pd
    t = pd.read_csv(path, dtype={"basin": str})
    row = t[t.basin.str.zfill(8) == gauge]
    if row.empty:
        raise KeyError(f"no FS sizes for {gauge} in {path}")
    return {"fractional_rho": json.loads(row.fractional_rho.iloc[0]), "shared_rho": json.loads(row.shared_rho.iloc[0])}


def additive_sd(share: float, r: float) -> float:
    """sigma with corr(X, X + sigma eps) = r for a component of variance share w (fs_structures.additive_sd)."""
    return float(np.sqrt(share * (1.0 / r ** 2 - 1.0)))


class _FractionalLattices(_Lattices):
    """_Lattices with each member's own error: Y_j = X_j + sigma_j eps, so each member has its own distribution."""

    def __init__(self, par, h, sigma: dict):
        super().__init__(par, h)
        self.sigma = dict(sigma)
        self.member = {}
        for j in self.comps:
            _, px, vx = self.lat[j]
            sg = self.sigma[j]
            lo, hi = vx[0] - 9 * sg, vx[-1] + 9 * sg
            ys = np.linspace(lo, hi, int(np.ceil((hi - lo) / (h / 4))) + 1)
            Fy = np.concatenate([norm.cdf((ys[k:k + 2000, None] - vx[None, :]) / sg) @ px
                                 for k in range(0, ys.size, 2000)])
            self.member[j] = (ys, np.maximum.accumulate(Fy))

    def posterior(self, j, yv):
        _, px, vx = self.lat[j]
        w = px * np.exp(-0.5 * ((yv - vx) / self.sigma[j]) ** 2)
        if not w.sum() > 0:
            raise ValueError(f"no posterior mass at y = {yv}")
        nz = np.flatnonzero(w > w.max() * 1e-13)
        a, b = nz[0], nz[-1] + 1
        return w[a:b] / w[a:b].sum(), vx[a:b]

    def quantile_posteriors(self, j, n_nodes, tail_power: float = 1.0):
        ys, Fy = self.member[j]
        t, w = _gl01(n_nodes)
        u, w = 1 - (1 - t) ** tail_power, w * tail_power * (1 - t) ** (tail_power - 1)
        return w, [(None, *self.posterior(j, float(np.interp(ui, Fy, ys)))) for ui in u]

    def second_moment(self, j):
        """E[mu_j(C_j)^2], mu_j the posterior mean of X_j given its member, on the member's fine grid."""
        ys, Fy = self.member[j]
        mid, mass = 0.5 * (ys[1:] + ys[:-1]), np.diff(Fy)
        _, px, vx = self.lat[j]
        out = 0.0
        for k in range(0, mid.size, 2000):
            K_ = np.exp(-0.5 * ((mid[k:k + 2000, None] - vx[None, :]) / self.sigma[j]) ** 2) * px[None, :]
            mu = (K_ @ vx) / np.maximum(K_.sum(1), 1e-300)
            out += float(mass[k:k + 2000] @ mu ** 2)
        return out


def fractional_sets(par, sizes: dict, h: float = 0.02, n_nodes: int = 16, rho_nodes: int = 6,
                    free_form: bool = True) -> dict:
    """{tier: {member: contribution}} of the fractional structure, uncensored, each member given the other two and
    the time of year. Linear: closed form from the within-day covariances (Cov(O, C_j) = s^2 w_j, Var C_j = s^2 (w_j
    + sigma_j^2), the members independent). Nonlinear: the conditional mean is additive in the members, so the share
    is s^2 A_j / (Var O - s^2 sum_{k != j} A_k), A_j = E[mu_j(C_j)^2]. Free-form: as free_form_base, with the members'
    own posteriors."""
    _require_no_floor(par)
    comps = [c for c in COMPONENTS if c in par["shares"]]
    sigma = {c: additive_sd(par["shares"][c], sizes["fractional_rho"][c]) for c in comps}
    FL = _FractionalLattices(par, h, sigma)
    s2, vo = par["s"] ** 2, _var_obs(par)
    n = len(comps) + 1
    cov = np.zeros((n, n))
    cov[0, 0] = np.mean(vo)
    for a, c in enumerate(comps, start=1):
        cov[0, a] = cov[a, 0] = np.mean(s2) * par["shares"][c]
        cov[a, a] = np.mean(s2) * (par["shares"][c] + sigma[c] ** 2)
    A = {c: FL.second_moment(c) for c in comps}
    out = {"linear": {}, "nonlinear": {}, "sigma": sigma,
           "free_form": free_form_base(par, h, n_nodes, rho_nodes, lattices=FL) if free_form else None}
    for a, c in enumerate(comps, start=1):
        out["linear"][c] = _partial_r2(cov, 0, a, [b for b in range(1, n) if b != a])
        rest = sum(A[k] for k in comps if k != c)
        out["nonlinear"][c] = float(np.sum(s2 * A[c]) / np.sum(vo - s2 * rest))
    return out


# ------------------------------------------------------------------ fractional members, censored
#
# A fractional member carries no seasonal mean: C_j / s = Y_j = X_j + sigma_j eps. It is censored at t_j, the 0.9
# quantile of its own distribution pooled over the days, so on day d it is at its threshold when Y_j <= t_j / s(d),
# and X_j's posterior there is proportional to P(X_j in cell) Phi((t_j / s - x) / sigma_j), exactly. The other
# members enter uncensored. Every tier as in censored_base and censored_moment_tiers, with each member's own
# distribution.

def _frac_FY(FL, j, y):
    ys, Fy = FL.member[j]
    return float(np.interp(y, ys, Fy, left=0.0, right=1.0))


def _frac_below(FL, j, c):
    _, px, vx = FL.lat[j]
    w = px * norm.cdf((c - vx) / FL.sigma[j])
    if not w.sum() > 0:
        return None
    nz = np.flatnonzero(w > w.max() * 1e-13)
    a, b = nz[0], nz[-1] + 1
    return w[a:b] / w[a:b].sum(), vx[a:b]


def _frac_nodes(FL, j, n, c=None):
    """Gauss-Legendre nodes on member j's probability scale above F_j(c) (all of it for c None), weights summing to
    1 - F_j(c), with each node's value and posterior."""
    ys, Fy = FL.member[j]
    u0 = 0.0 if c is None else _frac_FY(FL, j, c)
    t, w = _gl01(n)
    u, w = u0 + (1 - u0) * t, w * (1 - u0)
    out = []
    for ui in u:
        y = float(np.interp(ui, Fy, ys))
        out.append((y, *FL.posterior(j, y)))
    return w, out


def _frac_measure(FL, j):
    ys, Fy = FL.member[j]
    return 0.5 * (ys[1:] + ys[:-1]), np.diff(Fy)


def fractional_thresholds(par, FL, q: float = CENSORING_QUANTILE) -> dict:
    """{j: t_j}: each fractional member's q quantile, pooled over the calendar days (C_j = s Y_j)."""
    out = {}
    for j in FL.comps:
        P = lambda t: float(np.mean([_frac_FY(FL, j, v) for v in t / par["s"]]))
        lo, hi = float(np.min(par["s"]) * FL.member[j][0][0]), float(np.max(par["s"]) * FL.member[j][0][-1])
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if P(mid) < q else (lo, mid)
        out[j] = 0.5 * (lo + hi)
    return out


def censored_fractional(par, sizes: dict, h: float = 0.02, n_nodes: int = 8, n_above: int = 8, n_grid: int = 48,
                        n_band: int = 30, n_days: int = 12, group: int = 8, du_frac: float = 1 / 12,
                        quantile: float = CENSORING_QUANTILE, censored_mean: bool = True, days=None,
                        tiers=("free_form", "nonlinear", "linear")) -> dict:
    """{tier: {member: contribution}} of the fractional structure under censoring, each member censored and the
    others not, given the time of year; defined as in censored_base."""
    import itertools
    _require_no_floor(par)
    comps = [c for c in COMPONENTS if c in par["shares"]]
    sigma = {c: additive_sd(par["shares"][c], sizes["fractional_rho"][c]) for c in comps}
    FL = _FractionalLattices(par, h, sigma)
    sd = par["obs_sd"] / 2.0
    du = sd * du_frac
    tO = censoring_thresholds(par, FL, quantile)["O"]
    tj = fractional_thresholds(par, FL, quantile)
    days = _days(n_days) if days is None else np.asarray(days)
    prior = {c: (FL.lat[c][1], FL.lat[c][2]) for c in comps}
    xT, wT = 0.5 * (FL.ys[1:] + FL.ys[:-1]), np.diff(FL.Fy)          # the truth's sum of components
    out = {t: {} for t in tiers}
    out["thresholds"] = {"O": tO, **tj}
    if "free_form" in tiers:
        post = {c: _frac_nodes(FL, c, n_nodes) for c in comps}
        for j in comps:
            a, b = [c for c in comps if c != j]
            vals = []
            for d in days:
                m, s_ = par["m"][d], par["s"][d]
                rho, cut, cj = m / s_, np.log(tO / s_), tj[j] / s_
                Fc = _frac_FY(FL, j, cj)
                bl = _frac_below(FL, j, cj) if Fc > 0 else None
                wa, above = _frac_nodes(FL, j, n_above, cj)
                H0 = H1 = 0.0
                for (w1, (_, q1_, v1_)), (w2, (_, q2_, v2_)) in itertools.product(zip(*post[a]), zip(*post[b])):
                    wt = w1 * w2
                    base = [(None, q1_, v1_), (None, q2_, v2_)]
                    q0, v0 = _sum_mixture(base + [(None, *prior[j])])
                    H0 += wt * _mixed_entropy_log(q0, rho + v0, sd, du, cut)
                    if bl is not None:
                        q, v = _sum_mixture(base + [(None, *bl)])
                        H1 += wt * Fc * _mixed_entropy_log(q, rho + v, sd, du, cut)
                    for w_, (_, qk, vk) in zip(wa, above):
                        q, v = _sum_mixture(base + [(None, qk, vk)])
                        H1 += wt * w_ * _mixed_entropy_log(q, rho + v, sd, du, cut)
                vals.append(H0 - H1)
            out["free_form"][j] = float(np.mean(vals))
            out.setdefault("free_form_by_day", {})[j] = list(map(float, vals))
    if "nonlinear" in tiers or "linear" in tiers:
        meas = {c: _coarse(*_frac_measure(FL, c), group) for c in comps}
        nodes = {}
        for c in comps:
            ys, Fy = FL.member[c]
            z = np.linspace(-6.0, 6.5, n_grid)
            nd = np.interp(norm.cdf(z), Fy, ys)
            if n_band:
                # where the member crosses its own threshold, and where the flow crosses the observations' threshold
                cs = np.concatenate([tj[c] / par["s"], (tO - par["m"]) / par["s"]])
                nd = np.concatenate([nd, np.linspace(cs.min() - 0.3, cs.max() + 0.3, n_band)])
            nodes[c] = np.unique(np.clip(nd, ys[0], ys[-1]))
        Imat = {c: _interp_matrix(nodes[c], meas[c][0]) for c in comps}
        G = {c: [_place(*FL.posterior(c, y), h) for y in nodes[c]] for c in comps}
        P = {c: _place(*prior[c], h) for c in comps}
        lo, hi = _sum_range(FL, h)
        n_abs = np.arange(lo, hi + 1)
        acc = {c: {"num": 0.0, "den": 0.0, "lin": []} for c in comps}
        for d in days:
            m, s_ = par["m"][d], par["s"][d]
            rho, tau = m / s_, tO / s_
            A = np.maximum(rho + n_abs * h, 1e-300)
            za = (np.log(tau / A) + sd * sd / 2) / sd
            phi = tau * norm.cdf(za) + A * norm.cdf(sd - za)
            EO, EO2 = _censored_moments(wT, xT, rho, tau, sd)
            Phi = lambda o, g: (o, np.correlate(phi, g, mode="valid"))

            def Mv(o_, g_, Pk):
                ok, cor = Pk
                st = o_ + ok - lo
                assert st >= 0, "lattice range too small"
                return float(g_ @ cor[st:st + g_.size])

            for j in comps:
                a, b = [c for c in comps if c != j]
                cj = tj[j] / s_
                xj, wj = meas[j]
                Fc = _frac_FY(FL, j, cj)
                bl = _frac_below(FL, j, cj) if Fc > 0 else None
                Pb = Phi(*_place(*bl, h)) if bl is not None else None
                up = np.unique(np.concatenate([[max(cj, nodes[j][0])], nodes[j][nodes[j] > cj]]))
                Pa = [Phi(*_place(*FL.posterior(j, y), h)) for y in up]
                xa, wa_ = _above(FL.member[j][0], FL.member[j][1], cj, group)
                Iup = _interp_matrix(up, xa)
                Pj = Phi(*P[j])
                M0 = np.zeros((len(nodes[a]), len(nodes[b])))
                D = np.zeros_like(M0)
                for ia, (oa, ga) in enumerate(G[a]):
                    for ib, (ob, gb) in enumerate(G[b]):
                        gab, oab = np.convolve(ga, gb), oa + ob
                        m0 = Mv(oab, gab, Pj)
                        M0[ia, ib] = m0
                        m1 = np.array([Mv(oab, gab, Pk) for Pk in Pa])
                        t = float(wa_ @ (Iup @ m1 - m0) ** 2)
                        if Pb is not None:
                            t += Fc * (Mv(oab, gab, Pb) - m0) ** 2
                        D[ia, ib] = t
                Ia, Ib = Imat[a], Imat[b]
                wA, wB = meas[a][1], meas[b][1]
                F0 = Ia @ M0 @ Ib.T
                E = lambda X: float(wA @ X @ wB)
                EM0, EM0sq = E(F0), E(F0 ** 2)
                acc[j]["num"] += s_ * s_ * E(Ia @ D @ Ib.T)
                acc[j]["den"] += s_ * s_ * (EO2 - EM0sq)
                EYa, EYb = float(wA @ meas[a][0]), float(wB @ meas[b][0])
                VYa = float(wA @ meas[a][0] ** 2) - EYa ** 2
                VYb = float(wB @ meas[b][0] ** 2) - EYb ** 2
                covW = np.zeros((3, 3))
                covW[0, 0] = EM0sq - EM0 ** 2
                covW[0, 1] = covW[1, 0] = float((wA * meas[a][0]) @ F0 @ wB) - EM0 * EYa
                covW[0, 2] = covW[2, 0] = float(wA @ F0 @ (wB * meas[b][0])) - EM0 * EYb
                covW[1, 1], covW[2, 2] = VYa, VYb
                # the member's own one-dimensional integrals on its fine grid (a narrow member's spread is
                # comparable to the merged groups' width)
                gpp, opp = np.convolve(P[a][1], P[b][1]), P[a][0] + P[b][0]
                mj = np.array([Mv(opp, gpp, Pk) for Pk in Pa])
                xf, wf = _frac_measure(FL, j)
                xfa, wfa = _above(FL.member[j][0], FL.member[j][1], cj, 1)
                E_CO = float(wfa @ (xfa * (_interp_matrix(up, xfa) @ mj)))
                E_CO += Fc * cj * Mv(opp, gpp, Pb) if Pb is not None else 0.0
                cstar = np.maximum(xf, cj)
                E_C, E_C2 = float(wf @ cstar), float(wf @ cstar ** 2)
                cw = covW if censored_mean else covW[1:, 1:]
                cwo = covW[0] if censored_mean else covW[0, 1:]
                acc[j]["lin"].append((s_ * s_ * (EO2 - EO ** 2), s_ * s_ * cw, s_ * s_ * cwo,
                                      s_ * s_ * (E_CO - E_C * EO), s_ * s_ * (E_C2 - E_C ** 2)))
        mo = _moment_answers(acc, None)
        for t in ("nonlinear", "linear"):
            if t in tiers:
                out[t] = mo[t]
        out["raw"] = acc
    return out


STRUCTURES_LADDER = [
    dict(one=dict(h=0.02, n_above=16), frac=dict(h=0.02, n_nodes=12, rho_nodes=6),
         frac_cens=dict(h=0.02, n_nodes=8, n_above=8, n_grid=48, n_band=30),
         shared_nl=dict(h=0.02, n_grid=80, n_eps0=12, n_eps=61), shared_ff=dict(h=0.02, n_nodes=8, n_eps0=8, n_eps=31,
                                                                              rho_nodes=4),
         shared_cens_ff=dict(h=0.02, n_nodes=8, n_above=8, n_eps0=8, n_eps=31),
         shared_cens_mt=dict(h=0.02, n_grid=32, n_band=12, n_cgrid=16, n_eps0=8, n_eps=31)),
    dict(one=dict(h=0.01, n_above=24), frac=dict(h=0.01, n_nodes=16, rho_nodes=8),
         frac_cens=dict(h=0.01, n_nodes=12, n_above=12, n_grid=96, n_band=60),
         shared_nl=dict(h=0.01, n_grid=120, n_eps0=16, n_eps=81), shared_ff=dict(h=0.01, n_nodes=12, n_eps0=12,
                                                                                n_eps=41, rho_nodes=6),
         shared_cens_ff=dict(h=0.01, n_nodes=12, n_above=12, n_eps0=12, n_eps=41),
         shared_cens_mt=dict(h=0.01, n_grid=44, n_band=20, n_cgrid=24, n_eps0=12, n_eps=41)),
]


def _structures_chunk(args):
    gauge, sizes, days, lv = args
    par = basin(gauge)
    return {"one_u": one_informative(par, days=days, raw=True, **lv["one"]),
            "one_c": one_informative(par, days=days, raw=True, censored=True, **lv["one"]),
            "frac_c": censored_fractional(par, sizes, days=days, **lv["frac_cens"]),
            "shared_c_ff": shared_censored_free_form(par, sizes, days=days, by_day=True, **lv["shared_cens_ff"]),
            "shared_c_mt": shared_censored_moments(par, sizes, days=days, raw=True, **lv["shared_cens_mt"])}


def structures_ladder(gauge: str, sizes_csv: str, levels=STRUCTURES_LADDER, workers: int = 1, days=None) -> dict:
    """The one-informative, fractional and shared-errors structures' answers, uncensored and censored, on every
    calendar day, at each level, the days split among `workers` processes (the uncensored fractional and
    shared-errors answers are pooled over the days by their own construction and run once per level)."""
    import time
    from concurrent.futures import ProcessPoolExecutor
    sizes = load_fs_sizes(sizes_csv, gauge)
    par = basin(gauge)
    days = np.arange(N_DAYS) if days is None else np.asarray(days)
    chunks = [days[i::workers] for i in range(workers) if len(days[i::workers])]
    rows = []
    for lv in levels:
        t = time.time()
        with ProcessPoolExecutor(len(chunks)) as ex:
            parts = list(ex.map(_structures_chunk, [(gauge, sizes, list(map(int, c)), lv) for c in chunks]))
        res = {}
        for key, name in (("one_u", "one_informative"), ("one_c", "one_informative_censored")):
            ff = sum((pt[key]["ff"] for pt in parts), [])
            tot = {k: sum(pt[key][k] for pt in parts) for k in ("num", "den", "cov", "vO", "vC")}
            res[f"free_form:{name}:S_i"] = float(np.mean(ff))
            res[f"nonlinear:{name}:S_i"] = tot["num"] / tot["den"]
            res[f"linear:{name}:S_i"] = tot["cov"] ** 2 / (tot["vO"] * tot["vC"])
        fr = fractional_sets(par, sizes, **lv["frac"])
        for tier in ("free_form", "nonlinear", "linear"):
            for j, v in fr[tier].items():
                res[f"{tier}:fractional:{j}"] = v
        acc = _combine([pt["frac_c"]["raw"] for pt in parts])
        mo = _moment_answers(acc, None)
        for tier in ("nonlinear", "linear"):
            for j, v in mo[tier].items():
                res[f"{tier}:fractional_censored:{j}"] = v
        for j in parts[0]["frac_c"]["free_form_by_day"]:
            res[f"free_form:fractional_censored:{j}"] = float(np.mean(sum(
                (pt["frac_c"]["free_form_by_day"][j] for pt in parts), [])))
        # shared errors: uncensored (pooled over the days by construction), censored (every day)
        for j, v in shared_linear(par, sizes).items():
            res[f"linear:shared_errors:{j}"] = v
        for j, v in shared_nonlinear(par, sizes, **lv["shared_nl"]).items():
            res[f"nonlinear:shared_errors:{j}"] = v
        for j, v in shared_free_form(par, sizes, **lv["shared_ff"]).items():
            res[f"free_form:shared_errors:{j}"] = v
        for j in parts[0]["shared_c_ff"]:
            res[f"free_form:shared_errors_censored:{j}"] = float(np.mean(sum((pt["shared_c_ff"][j] for pt in parts), [])))
        sacc = _add_cov([pt["shared_c_mt"] for pt in parts])
        for j, v in sacc.items():
            res[f"nonlinear:shared_errors_censored:{j}"] = float(v["num"] / v["den"])
            res[f"linear:shared_errors_censored:{j}"] = _partial_r2(v["cov"], 0, 1, [2, 3, 4, 5])
        rows.append(res)
        print(f"level {len(rows)}: {time.time() - t:.0f} s", flush=True)
    return {"gauge": gauge, "sizes": sizes, "levels": levels,
            "answers": {k: {"values": [r[k] for r in rows],
                            "last_difference": abs(rows[-1][k] - rows[-2][k]) if len(rows) > 1 else None}
                        for k in rows[0]}}


# ------------------------------------------------------------------ shared errors
#
# Each shared-errors specialist is S_j = m + s (X_j + sigma_j eps + E_j) (fs_structures): its own component, one
# common error eps (a unit Gaussian, the same in every specialist) times its own sigma_j (from shared_rho), and its
# own independent copies E_j. Given eps, the specialists are independent and Y_j - sigma_j eps has the distribution
# f_Y of an ordinary specialist, so every conditional quantity is a mixture over eps with weights proportional to
# phi(eps) prod_k f_Y(y_k - sigma_k eps) over the observed specialists, and X_k's posterior given eps is the ordinary
# one at y_k - sigma_k eps. An unobserved X_k is independent of the observed specialists.

def shared_linear(par, sizes: dict) -> dict:
    """{member: the squared partial correlation of O and S_j given the other specialists and the time of year}, in
    closed form: Cov(O, S_j) = s^2 w_j, Var S_j = s^2 (1 + sigma_j^2), Cov(S_j, S_k) = s^2 sigma_j sigma_k."""
    comps = [c for c in COMPONENTS if c in par["shares"]]
    sg = {c: additive_sd(par["shares"][c], sizes["shared_rho"][c]) for c in comps}
    s2 = np.mean(par["s"] ** 2)
    n = len(comps) + 1
    cov = np.zeros((n, n))
    cov[0, 0] = np.mean(_var_obs(par))
    for a, c in enumerate(comps, start=1):
        cov[0, a] = cov[a, 0] = s2 * par["shares"][c]
        for b, d in enumerate(comps, start=1):
            cov[a, b] = s2 * ((1.0 if a == b else 0.0) + sg[c] * sg[d])
    return {c: _partial_r2(cov, 0, a, [b for b in range(1, n) if b != a]) for a, c in enumerate(comps, start=1)}


class _SharedTables:
    """f_Y and each component's posterior mean mu_k(y) = E[X_k | Y_k = y] on a grid, for the mixtures over eps."""

    def __init__(self, par, h, step=None):
        self.L = L = _Lattices(par, h)
        step = step or h
        lo = L.ys[int(np.searchsorted(L.Fy, 1e-14))]
        self.y = np.arange(lo, L.ys[-1], step)
        self.f = np.maximum(L.fY(self.y), 0.0)
        self.mu = {}
        for k in L.comps:
            vals = []
            for yv in self.y:
                try:
                    q, v = L.posterior(k, yv)
                    vals.append(float(q @ v))
                except ValueError:
                    vals.append(np.nan)
            vals = np.array(vals)
            ok = np.isfinite(vals)
            self.mu[k] = np.interp(self.y, self.y[ok], vals[ok])

    def logf(self, y):
        return np.log(np.maximum(np.interp(y, self.y, self.f, left=0.0, right=0.0), 1e-300))

    def mean(self, k, y):
        return np.interp(y, self.y, self.mu[k])


def _gram(nodes, x, w):
    """G[i, k] = sum_m w_m phi_i(x_m) phi_k(x_m), phi the hat functions on the nodes: with it, the integral of the
    product of two piecewise-linear interpolants is f' G g exactly, against the masses (x, w), so a function that
    grows into the tail is squared exactly after interpolation (Davis and Rabinowitz, 1984, product integration)."""
    I = _interp_matrix(nodes, x)
    return I.T @ (w[:, None] * I)


def shared_nonlinear(par, sizes: dict, h: float = 0.02, n_grid: int = 32, n_eps0: int = 20, n_eps: int = 161) -> dict:
    """{member: the share of the variation of O left by E[O | S_-j, d] that E[O | S, d] explains, pooled over the
    days}. Uncensored, E[O | .] = s (rho + sum_k E[X_k | .]) (E w = 1), and sum_k E[X_k | .] does not depend on the
    day, so one integral serves every day: N_j = E[(M_1 - M_0)^2] and V_j = E[M_0^2] in units of s, share =
    sum_d s^2 N_j / sum_d (Var O - s^2 V_j). The outer integral is over the true eps (Gauss-Hermite) and the three
    Y'_k = Y_k - sigma_k eps (independent, each f_Y): the conditional means on a grid of the Y'_k, multilinear between
    the nodes, integrated against Y's exact masses through the Gram matrix of the hat functions (_gram). The inner
    mixture over eps is on a uniform grid of n_eps points over [-7, 7]."""
    _require_no_floor(par)
    T = _SharedTables(par, h)
    L = T.L
    comps = L.comps
    sg = np.array([additive_sd(par["shares"][c], sizes["shared_rho"][c]) for c in comps])
    C = _Censored(par, L)
    x_f, w_f = C._measure()
    nodes = _grid_nodes(L, n_grid)
    G = _gram(nodes, x_f, w_f)
    e0, we0 = np.polynomial.hermite_e.hermegauss(n_eps0)
    we0 = we0 / we0.sum()
    eg = np.linspace(-7, 7, n_eps)
    lphi = -0.5 * eg ** 2
    n = len(nodes)
    N = {c: 0.0 for c in comps}
    V = {c: 0.0 for c in comps}
    for e_true, w_e in zip(e0, we0):
        Y = [nodes + sg[k] * e_true for k in range(3)]
        lw = [T.logf(Y[k][:, None] - sg[k] * eg[None, :]) for k in range(3)]
        mu = [T.mean(comps[k], Y[k][:, None] - sg[k] * eg[None, :]) for k in range(3)]
        for j in range(3):
            a, b = [k for k in range(3) if k != j]
            l0 = lphi[None, None, :] + lw[a][:, None, :] + lw[b][None, :, :]
            l0 = l0 - l0.max(axis=2, keepdims=True)
            w0 = np.exp(l0)
            w0 /= w0.sum(axis=2, keepdims=True)
            M0 = np.einsum("abe,ae->ab", w0, mu[a]) + np.einsum("abe,be->ab", w0, mu[b])
            M1 = np.zeros((n, n, n))
            for ia in range(n):
                l1 = l0[ia][:, None, :] + lw[j][None, :, :]
                l1 = l1 - l1.max(axis=2, keepdims=True)
                w1 = np.exp(l1)
                w1 /= w1.sum(axis=2, keepdims=True)
                M1[ia] = (np.einsum("bje,be->bj", w1, mu[b]) + np.einsum("bje,je->bj", w1, mu[j]) +
                          w1 @ mu[a][ia])
            V[comps[j]] += w_e * float(np.einsum("ab,ac,bd,cd->", M0, G, G, M0))
            D = M1 - M0[:, :, None]
            GD = np.einsum("ap,pbj->abj", G, D)
            GD = np.einsum("bq,aqj->abj", G, GD)
            GD = np.einsum("jr,abr->abj", G, GD)
            N[comps[j]] += w_e * float(np.sum(D * GD))
    s2, vo = par["s"] ** 2, _var_obs(par)
    return {c: float(np.sum(s2 * N[c]) / np.sum(vo - s2 * V[c])) for c in comps}


def shared_free_form(par, sizes: dict, h: float = 0.02, n_nodes: int = 8, n_eps0: int = 8, n_eps: int = 41,
                     rho_nodes: int = 4, du_frac: float = 1 / 12, prune: float = 1e-10) -> dict:
    """{member: I(O; S_j | S_-j, d)} in nats for the shared-errors structure, uncensored: h(log O | S_-j, d) -
    h(log O | S, d), each conditional distribution of the truth a mixture over eps (weights below `prune` times the
    largest dropped), averaged over the true eps (Gauss-Hermite) and the Y'_k (equal steps of probability), with
    Chebyshev nodes in rho = m / s as in free_form_base."""
    import itertools
    _require_no_floor(par)
    L = _Lattices(par, h)
    T = _SharedTables(par, h)
    C = _Censored(par, L)
    comps = L.comps
    sg = np.array([additive_sd(par["shares"][c], sizes["shared_rho"][c]) for c in comps])
    sd = par["obs_sd"] / 2.0
    du = sd * du_frac
    rho = par["m"] / par["s"]
    a_, b_ = float(rho.min()), float(rho.max())
    if b_ - a_ < 1e-9:
        rho_nodes = 1
    kk = np.arange(rho_nodes)
    xs = 0.5 * (a_ + b_) + 0.5 * (b_ - a_) * np.cos(np.pi * (kk + 0.5) / rho_nodes)
    wq, nd, _ = C.above_nodes(comps[0], None, n_nodes)
    yq = np.array([y for y, _, _ in nd])
    e0, we0 = np.polynomial.hermite_e.hermegauss(n_eps0)
    we0 = we0 / we0.sum()
    eg = np.linspace(-7, 7, n_eps)
    lphi = -0.5 * eg ** 2
    priors = {k: _place(L.lat[k][1], L.lat[k][2], h) for k in comps}

    def mixture(y, observed):
        """The truth's sum of components given the observed specialists' values y (dict k -> y_k): (offset, g)."""
        lw = lphi.copy()
        for k in observed:
            lw = lw + T.logf(y[k] - sg[comps.index(k)] * eg)
        w = np.exp(lw - lw.max())
        w /= w.sum()
        parts = []
        for e, we in zip(eg, w):
            if we < prune:
                continue
            o, g = 0, np.array([1.0])
            for k in comps:
                if k in observed:
                    ok, gk = _place(*L.posterior(k, y[k] - sg[comps.index(k)] * e), h)
                else:
                    ok, gk = priors[k]
                o, g = o + ok, np.convolve(g, gk)
            parts.append((o, g * we))
        o = min(p[0] for p in parts)
        n = max(p[0] + p[1].size for p in parts) - o
        G = np.zeros(n)
        for op, gp in parts:
            G[op - o:op - o + gp.size] += gp
        return o, G / G.sum()

    def ent(o, g, x):
        keep = g > 0
        return _entropy_log(g[keep], x + h * (o + np.arange(g.size))[keep], sd, du)

    full = np.zeros(rho_nodes)
    part = {c: np.zeros(rho_nodes) for c in comps}
    for e_true, w_e in zip(e0, we0):
        for idx in itertools.product(range(n_nodes), repeat=3):
            wt = w_e * np.prod([wq[i] for i in idx])
            y = {k: yq[i] + sg[n_] * e_true for n_, (k, i) in enumerate(zip(comps, idx))}
            o, g = mixture(y, comps)
            for r, x in enumerate(xs):
                full[r] += wt * ent(o, g, x)
        for j in comps:
            others = [k for k in comps if k != j]
            for idx in itertools.product(range(n_nodes), repeat=2):
                wt = w_e * np.prod([wq[i] for i in idx])
                y = {k: yq[i] + sg[comps.index(k)] * e_true for k, i in zip(others, idx)}
                o, g = mixture(y, others)
                for r, x in enumerate(xs):
                    part[j][r] += wt * ent(o, g, x)
    out = {}
    for j in comps:
        vals = part[j] - full
        out[j] = float(vals[0]) if rho_nodes == 1 else float(np.mean(
            np.polynomial.chebyshev.Chebyshev.fit(xs, vals, rho_nodes - 1, domain=[a_, b_])(rho)))
    return out


# ------------------------------------------------------------------ shared errors, censored
#
# The censored member S_j* and the uncensored others: given eps, as in censored_base with each specialist's value
# shifted by sigma_k eps. The mixture weights over eps are phi(eps) f_Y(y_a - sigma_a eps) f_Y(y_b - sigma_b eps)
# times f_Y(y_j - sigma_j eps) when S_j is above its threshold, or F_Y(c - sigma_j eps) when it is at it (c the
# threshold in Y's units on the day); X_j's posterior is then the ordinary one at y_j - sigma_j eps, or the
# below-posterior at c - sigma_j eps. Each shared-errors specialist is censored at the 0.9 quantile of its own
# distribution (Y + sigma_j eps), pooled over the days.

def shared_thresholds(par, L: _Lattices, sg: dict, q: float = CENSORING_QUANTILE, n_gh: int = 40) -> dict:
    """{k: t_k}: each shared-errors specialist's q quantile, pooled over the days; S_k = m + s (Y + sigma_k eps)."""
    e, we = np.polynomial.hermite_e.hermegauss(n_gh)
    we = we / we.sum()
    out = {}
    for k, sk in sg.items():
        def P(t):
            c = (t - par["m"]) / par["s"]
            return float(np.mean(np.interp(c[:, None] - sk * e[None, :], L.ys, L.Fy, left=0.0, right=1.0) @ we))
        lo, hi = float(np.min(par["m"] + par["s"] * (L.ys[0] - 8 * sk))), float(np.max(par["m"] + par["s"] * L.ys[-1]))
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if P(mid) < q else (lo, mid)
        out[k] = 0.5 * (lo + hi)
    return out


def shared_censored_free_form(par, sizes: dict, h: float = 0.02, n_nodes: int = 8, n_above: int = 8,
                              n_eps0: int = 8, n_eps: int = 41, n_days: int = 12, du_frac: float = 1 / 12,
                              quantile: float = CENSORING_QUANTILE, days=None, prune: float = 1e-10,
                              by_day: bool = False) -> dict:
    """{member: I(O*; S_j* | S_-j, d)} in nats for the shared-errors structure, the member censored and the others
    not: H(O* | S_-j) - [P(at the threshold | S_-j) H(O* | S_-j, at it) + E(H(O* | S); above it)], averaged over the
    true eps (Gauss-Hermite) and the Y'_k (equal steps of probability), on each day."""
    import itertools
    _require_no_floor(par)
    L = _Lattices(par, h)
    T = _SharedTables(par, h)
    C = _Censored(par, L)
    comps = L.comps
    sg = {c: additive_sd(par["shares"][c], sizes["shared_rho"][c]) for c in comps}
    sd = par["obs_sd"] / 2.0
    du = sd * du_frac
    tO = censoring_thresholds(par, L, quantile)["O"]
    tS = shared_thresholds(par, L, sg, quantile)
    days = _days(n_days) if days is None else np.asarray(days)
    wq, nd, _ = C.above_nodes(comps[0], None, n_nodes)
    yq = np.array([y for y, _, _ in nd])
    e0, we0 = np.polynomial.hermite_e.hermegauss(n_eps0)
    we0 = we0 / we0.sum()
    eg = np.linspace(-7, 7, n_eps)
    lphi = -0.5 * eg ** 2
    priors = {k: _place(L.lat[k][1], L.lat[k][2], h) for k in comps}
    logF = lambda y: np.log(np.maximum(np.interp(y, L.ys, L.Fy, left=0.0, right=1.0), 1e-300))

    def mixture(y, j=None, c=None):
        """The truth's components' sum given the others' values y (k -> y_k) and, for j, either its value (in y)
        or, with c given, that it is at or below c in Y's units: (offset, g)."""
        lw = lphi.copy()
        for k, yk in y.items():
            lw = lw + T.logf(yk - sg[k] * eg)
        if c is not None:
            lw = lw + logF(c - sg[j] * eg)
        w = np.exp(lw - lw.max())
        w /= w.sum()
        parts = []
        for e, we in zip(eg, w):
            if we < prune:
                continue
            o, g = 0, np.array([1.0])
            for k in comps:
                if k in y:
                    ok, gk = _place(*L.posterior(k, y[k] - sg[k] * e), h)
                elif c is not None and k == j:
                    bl = C.below(k, c - sg[k] * e)
                    if bl is None:
                        continue
                    ok, gk = _place(*bl, h)
                else:
                    ok, gk = priors[k]
                o, g = o + ok, np.convolve(g, gk)
            parts.append((o, g * we))
        o = min(p_[0] for p_ in parts)
        n = max(p_[0] + p_[1].size for p_ in parts) - o
        G = np.zeros(n)
        for op, gp in parts:
            G[op - o:op - o + gp.size] += gp
        return o, G / G.sum()

    out = {}
    for j in comps:
        a, b = [k for k in comps if k != j]
        vals = []
        for d in days:
            m, s_ = par["m"][d], par["s"][d]
            rho, cut = m / s_, np.log(tO / s_)
            c = (tS[j] - m) / s_
            ent = lambda og: _mixed_entropy_log(og[1][og[1] > 0], rho + h * (og[0] + np.arange(og[1].size))[og[1] > 0],
                                                sd, du, cut)
            H0 = H1 = 0.0
            for e_true, w_e in zip(e0, we0):
                Fb = L.FY_exact(c - sg[j] * e_true)               # P(S_j at its threshold | eps)
                wa, above, _ = C.above_nodes(j, c - sg[j] * e_true, n_above)
                for ia, ib in itertools.product(range(n_nodes), repeat=2):
                    wt = w_e * wq[ia] * wq[ib]
                    y = {a: yq[ia] + sg[a] * e_true, b: yq[ib] + sg[b] * e_true}
                    H0 += wt * ent(mixture(y))
                    if Fb > 0:
                        H1 += wt * Fb * ent(mixture(y, j, c))
                    for w_, (yj, _, _) in zip(wa, above):
                        H1 += wt * w_ * ent(mixture({**y, j: yj + sg[j] * e_true}))
            vals.append(H0 - H1)
        out[j] = list(map(float, vals)) if by_day else float(np.mean(vals))
    return out


def _shift_matrix(nodes, delta):
    """S with (S f)_i the local cubic (four-point Lagrange) interpolant of f at nodes_i + delta, clipped to the
    nodes' range, linear in the end intervals."""
    x = np.clip(nodes + delta, nodes[0], nodes[-1])
    n = len(nodes)
    S = np.zeros((n, n))
    i = np.clip(np.searchsorted(nodes, x, side="right") - 1, 0, n - 2)
    for r, (xr, ir) in enumerate(zip(x, i)):
        if ir == 0 or ir >= n - 2:
            f = (xr - nodes[ir]) / (nodes[ir + 1] - nodes[ir])
            S[r, ir], S[r, ir + 1] = 1 - f, f
            continue
        idx = np.arange(ir - 1, ir + 3)
        xs = nodes[idx]
        for a_ in range(4):
            others = np.delete(xs, a_)
            S[r, idx[a_]] = np.prod((xr - others) / (xs[a_] - others))
    return S


def shared_censored_moments(par, sizes: dict, h: float = 0.02, n_grid: int = 28, n_band: int = 12,
                            n_cgrid: int = 24, n_eps0: int = 12, n_eps: int = 41, n_days: int = 12,
                            quantile: float = CENSORING_QUANTILE, censored_mean: bool = True, days=None,
                            raw: bool = False, z_lo: float = -5.0, z_hi: float = 5.5):
    """{'nonlinear', 'linear'}: the shared-errors structure under censoring, each member censored, the others not,
    defined as in censored_base (the linear tier given the others, the time of year and the true censored means of
    O* and S_j* given the others, the latter no longer a function of the day alone, the members sharing eps).
    Given eps, the conditional mean of O* is the base set's at the shifted values y - sigma eps, so the base set's
    conditional means are computed once on a grid of Y' values each day (with the member's value, with its prior,
    and below thresholds c' on a grid) and mixed over eps by interpolation at the shifted values. The outer integral
    is over the true eps (Gauss-Hermite) and the Y'_k, through the Gram matrices of the hat functions (_gram), the
    member's own axis truncated at its threshold for the part above it."""
    _require_no_floor(par)
    L = _Lattices(par, h)
    T = _SharedTables(par, h)
    C = _Censored(par, L)
    comps = L.comps
    sg = {c: additive_sd(par["shares"][c], sizes["shared_rho"][c]) for c in comps}
    sd = par["obs_sd"] / 2.0
    tO = censoring_thresholds(par, L, quantile)["O"]
    tS = shared_thresholds(par, L, sg, quantile)
    days = _days(n_days) if days is None else np.asarray(days)
    x_f, w_f = C._measure()
    nodes = _grid_nodes(L, n_grid, z_lo, z_hi)
    if n_band:
        co = np.concatenate([(np.array(list(tS.values()))[:, None] - par["m"][None, :]) / par["s"][None, :],
                             ((tO - par["m"]) / par["s"])[None, :]]).ravel()
        nodes = np.unique(np.clip(np.concatenate([nodes, np.linspace(co.min() - 0.3, co.max() + 0.3, n_band)]),
                                  nodes[0], nodes[-1]))
    n = len(nodes)
    G = _gram(nodes, x_f, w_f)
    u1 = G.sum(axis=1)                                     # integral of each hat function
    uy = _interp_matrix(nodes, x_f).T @ (w_f * x_f)        # integral of y times each hat function
    EY, EY2 = float(w_f @ x_f), float(w_f @ x_f ** 2)
    e0, we0 = np.polynomial.hermite_e.hermegauss(n_eps0)
    we0 = we0 / we0.sum()
    eg = np.linspace(-7, 7, n_eps)
    lphi = -0.5 * eg ** 2
    Gp = {c: [_place(*L.posterior(c, y), h) for y in nodes] for c in comps}
    Pp = {c: _place(L.lat[c][1], L.lat[c][2], h) for c in comps}
    lo, hi = _sum_range(L, h)
    n_abs = np.arange(lo, hi + 1)
    logf = {c: T.logf(nodes[:, None] + 0.0 * eg[None, :]) for c in comps}   # placeholder, replaced per eps0 below
    acc = {c: {"num": 0.0, "den": 0.0, "cov": np.zeros((6, 6))} for c in comps}
    for d in days:
        m, s_ = par["m"][d], par["s"][d]
        rho, tau = m / s_, tO / s_
        A = np.maximum(rho + n_abs * h, 1e-300)
        za = (np.log(tau / A) + sd * sd / 2) / sd
        phi = tau * norm.cdf(za) + A * norm.cdf(sd - za)
        EO, EO2 = _censored_moments(w_f, x_f, rho, tau, sd)
        Phi = lambda o, g: (o, np.correlate(phi, g, mode="valid"))

        def Mv(o_, g_, Pk):
            ok, cor = Pk
            st = o_ + ok - lo
            assert st >= 0, "lattice range too small"
            return float(g_ @ cor[st:st + g_.size])

        for j in comps:
            a, b = [k for k in comps if k != j]
            sa, sb, sj = sg[a], sg[b], sg[j]
            c = (tS[j] - m) / s_
            # the base set's conditional means on the grid of Y' values
            PhiJ = [Phi(*g) for g in Gp[j]]
            PhiP = Phi(*Pp[j])
            cgrid = np.linspace(L.ys[int(np.searchsorted(L.Fy, 1e-14))], c + 7 * sj + 0.05, n_cgrid)
            PhiB = []
            for cv in cgrid:
                bl = C.below(j, cv)
                PhiB.append(Phi(*_place(*bl, h)) if bl is not None else None)
            Mfull = np.zeros((n, n, n))
            Mab = np.zeros((n, n))
            Mbel = np.zeros((n, n, n_cgrid))
            for ia, (oa, ga) in enumerate(Gp[a]):
                for ib, (ob, gb) in enumerate(Gp[b]):
                    gab, oab = np.convolve(ga, gb), oa + ob
                    Mab[ia, ib] = Mv(oab, gab, PhiP)
                    Mfull[ia, ib] = [Mv(oab, gab, Pk) for Pk in PhiJ]
                    Mbel[ia, ib] = [Mv(oab, gab, Pk) if Pk is not None else Mab[ia, ib] for Pk in PhiB]
            Fc = np.array([L.FY_exact(cv) for cv in cgrid])
            # the member's censored value, given eps: h1 = E[max(Y' + s_j eps, c)], h2 its second moment (+ rho)
            mx = np.maximum(x_f[None, :] + sj * eg[:, None], c)
            h1 = rho + mx @ w_f
            h2 = ((rho + mx) ** 2) @ w_f
            # weights of the member's value times the hat functions above its threshold, given eps: (n_eps, n)
            Ihat = _interp_matrix(nodes, x_f)
            Wc = np.stack([Ihat.T @ (w_f * (rho + np.maximum(x_f + sj * e, c))) for e in eg])
            num = den = 0.0
            V = np.zeros((6, 6))
            EC_exact = float(sum(w_e * (rho + np.maximum(x_f + sj * e_t, c) @ w_f) for e_t, w_e in zip(e0, we0)))
            for e_t, w_e in zip(e0, we0):
                ya, yb, yj = nodes + sa * e_t, nodes + sb * e_t, nodes + sj * e_t
                la = T.logf(ya[:, None] - sa * eg[None, :])                  # (n, n_eps)
                lb = T.logf(yb[:, None] - sb * eg[None, :])
                lj = T.logf(yj[:, None] - sj * eg[None, :])
                lF = np.log(np.maximum(np.interp(c - sj * eg, L.ys, L.Fy, left=0.0, right=1.0), 1e-300))
                l0 = lphi[None, None, :] + la[:, None, :] + lb[None, :, :]   # (n, n, n_eps)
                w0 = np.exp(l0 - l0.max(axis=2, keepdims=True))
                w0 /= w0.sum(axis=2, keepdims=True)
                lb_ = l0 + lF[None, None, :]
                wb = np.exp(lb_ - lb_.max(axis=2, keepdims=True))
                wb /= wb.sum(axis=2, keepdims=True)
                # the base set's means at the shifted values, for every eps node
                M0e = np.zeros((n, n, n_eps))
                Mbe = np.zeros((n, n, n_eps))
                Kce = np.zeros((n, n, n_eps))
                for k, e in enumerate(eg):
                    Sa, Sb = _shift_matrix(nodes, sa * (e_t - e)), _shift_matrix(nodes, sb * (e_t - e))
                    M0e[:, :, k] = Sa @ Mab @ Sb.T
                    cb = float(np.interp(c - sj * e, cgrid, np.arange(n_cgrid)))
                    i0 = min(int(cb), n_cgrid - 2)
                    fb = cb - i0
                    Mb_c = (1 - fb) * Mbel[:, :, i0] + fb * Mbel[:, :, i0 + 1]
                    Mbe[:, :, k] = Sa @ Mb_c @ Sb.T
                    Kj = np.einsum("abj,j->ab", Mfull, Wc[k])                # E[C* M | eps, Y'_ab] on the grid
                    Kce[:, :, k] = Sa @ Kj @ Sb.T
                M0 = np.einsum("abe,abe->ab", w0, M0e)
                M1b = np.einsum("abe,abe->ab", wb, Mbe)
                gC = w0 @ h1
                hCC = w0 @ h2
                hCO = np.einsum("abe,abe->ab", w0, Kce)
                # above the threshold: the full conditional mean, mixed over eps with f_Y(y_j - s_j eps) too
                D = np.zeros((n, n, n))
                for k, e in enumerate(eg):
                    Sa, Sb = _shift_matrix(nodes, sa * (e_t - e)), _shift_matrix(nodes, sb * (e_t - e))
                    Sj = _shift_matrix(nodes, sj * (e_t - e))
                    Mk = np.einsum("pa,abj->pbj", Sa, Mfull)
                    Mk = np.einsum("qb,pbj->pqj", Sb, Mk)
                    Mk = np.einsum("rj,pqj->pqr", Sj, Mk)
                    lw = l0[:, :, k][:, :, None] + lj[None, None, :, k]
                    if k == 0:
                        num1, den1 = np.zeros((n, n, n)), np.full((n, n, n), -np.inf)
                        stack = []
                    stack.append((lw, Mk))
                lmax = np.max(np.stack([s_[0] for s_ in stack]), axis=0)
                wsum = np.zeros((n, n, n))
                M1a = np.zeros((n, n, n))
                for lw, Mk in stack:
                    w_ = np.exp(lw - lmax)
                    wsum += w_
                    M1a += w_ * Mk
                M1a /= wsum
                # the member's axis: masses above its threshold c - s_j e_t in Y'
                cut = c - sj * e_t
                xk, wk_ = _above(L.ys, L.Fy, cut, 1, L.FY_exact)
                Gj = _gram(nodes, xk, wk_) if xk.size else np.zeros((n, n))
                Pb_ = L.FY_exact(cut)
                Dd = M1a - M0[:, :, None]
                GD = np.einsum("ap,pbj->abj", G, Dd)
                GD = np.einsum("bq,aqj->abj", G, GD)
                GD = np.einsum("jr,abr->abj", Gj, GD)
                Db = M1b - M0
                num += w_e * (float(np.sum(Dd * GD)) + Pb_ * float(np.einsum("ab,ac,bd,cd->", Db, G, G, Db)))
                q2 = lambda X, Y: float(np.einsum("ab,ac,bd,cd->", X, G, G, Y))
                l2 = lambda X: float(u1 @ X @ u1)
                EM0, EM0sq, EgC = l2(M0), q2(M0, M0), l2(gC)
                den += w_e * EM0sq
                # second moments about the exact means (EO, EC), so that a nearly constant g_C loses no precision
                M0c, gCc = M0 - EO, gC - EC_exact
                # within-day moments of (O*, C*, S_a, S_b, g_O, g_C), accumulated over the true eps
                ESa = float(uy @ M0 @ u1) + sa * e_t * EM0      # E[(Y'_a + s_a e) g_O] pieces, below
                mom = {   # central moments about EO, EC and the members' exact means
                    "gO": EM0 - EO, "gO2": q2(M0c, M0c), "gC": EgC - EC_exact, "gC2": q2(gCc, gCc),
                    "gOgC": q2(M0c, gCc),
                    "CO": l2(hCO - EC_exact * M0 - EO * gC + EO * EC_exact),
                    "CC": l2(hCC - 2 * EC_exact * gC + EC_exact ** 2),
                    "aO": float(uy @ M0c @ u1) - EY * l2(M0c) + sa * e_t * l2(M0c),
                    "bO": float(u1 @ M0c @ uy) - EY * l2(M0c) + sb * e_t * l2(M0c),
                    "aC": float(uy @ gCc @ u1) - EY * l2(gCc) + sa * e_t * l2(gCc),
                    "bC": float(u1 @ gCc @ uy) - EY * l2(gCc) + sb * e_t * l2(gCc),
                    "a": sa * e_t, "b": sb * e_t,
                }
                for key_, v_ in mom.items():
                    acc[j].setdefault("_m", {}).setdefault(key_, 0.0)
                    acc[j]["_m"][key_] += w_e * v_
            mm = acc[j].pop("_m")
            Va = 1.0 + sa * sa
            Vb = 1.0 + sb * sb
            # every entry from moments about EO, EC and the members' means: Cov(X, Y) = E[X'Y'] - E[X']E[Y']
            mm["gO"] = mm["gO"]                      # E[g_O] - EO (zero up to the quadrature)
            V[0, 0] = EO2 - EO ** 2
            V[1, 1] = mm["CC"] - mm["gC"] ** 2
            V[0, 1] = mm["CO"] - mm["gO"] * mm["gC"]
            V[2, 2], V[3, 3], V[2, 3] = Va, Vb, sa * sb
            V[4, 4] = mm["gO2"] - mm["gO"] ** 2
            V[5, 5] = mm["gC2"] - mm["gC"] ** 2
            V[4, 5] = mm["gOgC"] - mm["gO"] * mm["gC"]
            V[2, 4], V[3, 4] = mm["aO"] - mm["a"] * mm["gO"], mm["bO"] - mm["b"] * mm["gO"]
            V[2, 5], V[3, 5] = mm["aC"] - mm["a"] * mm["gC"], mm["bC"] - mm["b"] * mm["gC"]
            V[0, 2], V[0, 3], V[0, 4], V[0, 5] = V[2, 4], V[3, 4], V[4, 4], V[4, 5]
            V[1, 2], V[1, 3], V[1, 4], V[1, 5] = V[2, 5], V[3, 5], V[4, 5], V[5, 5]
            acc[j]["num"] += s_ * s_ * num
            acc[j]["den"] += s_ * s_ * (EO2 - den)
            acc[j]["cov"] += s_ * s_ * (np.triu(V) + np.triu(V, 1).T)
    if raw:
        return acc
    out = {"nonlinear": {}, "linear": {}}
    for j in comps:
        out["nonlinear"][j] = float(acc[j]["num"] / acc[j]["den"])
        out["linear"][j] = _partial_r2(acc[j]["cov"], 0, 1, [2, 3, 4, 5] if censored_mean else [2, 3])
    return out


# ------------------------------------------------------------------ the known-answers file
#
# The answers are collected into one text file in the repository (validation/synthetic/data/c11_known_answers.json),
# so that the FS runs are scored on any machine without recomputing them. For each basin, structure, mode
# (uncensored, censored) and equivalent minimal set (its members' names, sorted and joined by commas), each member's
# contribution given the other members of its set, in each tier: the value at the finest level, its tolerance (the
# difference between the last two levels, or a closed form's rounding), and its side of the acceptance floor
# (R^2 = 0.02 in every tier, 0.0101 nats on the free-form scale), settled only when the value is more than three
# tolerances from the floor (G.5.3, Verification and tolerance; C11).

KNOWN_ANSWERS = os.path.join(os.path.dirname(__file__), "data", "c11_known_answers.json")
FLOOR_R2 = 0.02
FLOORS = {"linear": FLOOR_R2, "nonlinear": FLOOR_R2, "free_form": -0.5 * np.log(1 - FLOOR_R2)}
NAME = {"fast": "S_s", "inter": "S_i", "base": "S_b"}
FRAC_NAME = {"fast": "C_s", "inter": "C_i", "base": "C_b"}


def _entry(values, tier, closed_form=False):
    v = [float(x) for x in (values if isinstance(values, (list, tuple)) else [values])]
    value = v[-1]
    tol = abs(v[-1] - v[-2]) if len(v) > 1 else (1e-9 * max(abs(value), 1e-12) if closed_form else None)
    if tol is None:
        raise ValueError("a numerical answer needs two levels for its tolerance")
    floor = FLOORS[tier]
    side = "above" if value - 3 * tol > floor else "below" if value + 3 * tol < floor else "unsettled"
    return {"value": value, "tolerance": tol, "levels": v, "side": side}


def _set_id(names):
    return ",".join(sorted(names))


def _nonlinear_base_exact(par, h):
    """The base set's uncensored nonlinear shares from the exact posterior means on Y's fine grid (the
    sum_lattice means of nonlinear_base are noisy at a coarse step)."""
    T = _SharedTables(par, h, step=h / 2)
    x, w = _Censored(par, T.L)._measure()
    A = {k: float(w @ T.mean(k, x) ** 2) for k in T.L.comps}
    s2, vo = par["s"] ** 2, _var_obs(par)
    return {c: float(np.sum(s2 * A[c]) / np.sum(vo - s2 * sum(A[k] for k in A if k != c))) for c in A}


def collect_answers(gauge: str, uncensored_ff: str, censored_base: str, censored_B: str, censored_moments: str,
                    structures: str, out: str = KNOWN_ANSWERS) -> dict:
    """The basin's known answers from its runs' outputs (JSON files from this module's runners), with the
    uncensored composites' linear answers in closed form and their nonlinear answers computed here at two steps.
    The censored base set's and B's nonlinear and linear answers come from the --moments-only rerun (CHANGELOG 339),
    their free-form answers from the earlier runs. Adds the basin to the file, replacing any earlier entry."""
    import ast
    import json
    par = basin(gauge)
    load = lambda f: json.load(open(f))
    comps = [c for c in COMPONENTS if c in par["shares"]]
    base_set = _set_id(NAME[c] for c in comps)
    b_set = lambda b: _set_id(["B"] + [NAME[c] for c in comps if c != b])
    A = {"composites": {"uncensored": {}, "censored": {}}}
    U, Cn = A["composites"]["uncensored"], A["composites"]["censored"]
    for key in [base_set] + [b_set(b) for b in comps]:
        U[key], Cn[key] = {}, {}
    # uncensored, free-form: the refinement run (keys like "('B for fast', 'B')"; ('B for b', 'B') is the base set's S_b)
    ff = {ast.literal_eval(k): e["values"] for k, e in load(uncensored_ff)["contributions"].items()}
    for (st, mem), v in ff.items():
        b = st.split()[-1]
        if mem == "B":
            U[base_set].setdefault(NAME[b], {})["free_form"] = _entry(v, "free_form")
            U[b_set(b)].setdefault("B", {})["free_form"] = _entry(v, "free_form")
        else:
            U[b_set(b)].setdefault(NAME[mem], {})["free_form"] = _entry(v, "free_form")
    # uncensored, linear (closed form) and nonlinear (two steps)
    for c, v in linear_base(par).items():
        U[base_set][NAME[c]]["linear"] = _entry(v, "linear", closed_form=True)
    for (st, mem), v in linear_composite_sets(par).items():
        U[b_set(st.split()[-1])].setdefault(NAME.get(mem, mem), {})["linear"] = _entry(v, "linear", closed_form=True)
    nb = [_nonlinear_base_exact(par, h) for h in (0.02, 0.01)]
    for c in comps:
        U[base_set][NAME[c]]["nonlinear"] = _entry([n[c] for n in nb], "nonlinear")
        U[b_set(c)]["B"]["nonlinear"] = _entry([n[c] for n in nb], "nonlinear")
    nc = [nonlinear_composite_sets(par, h=h) for h in (0.02, 0.01)]
    for (st, mem) in nc[0]:
        if mem != "B":
            U[b_set(st.split()[-1])][NAME[mem]]["nonlinear"] = _entry([n[(st, mem)] for n in nc], "nonlinear")
    # censored
    cb = load(censored_base)["answers"]                  # "tier:member" (the first censored run)
    for k, e in cb.items():
        tier, c = k.split(":")
        if tier == "free_form":
            Cn[base_set].setdefault(NAME[c], {})["free_form"] = _entry(e["values"], tier)
    for fname in (censored_B, censored_moments):
        for k, e in load(fname)["answers"].items():
            tier, st, mem = k.split(":")
            if fname == censored_B and tier != "free_form" and mem == "B":
                continue                                 # superseded by the --moments-only rerun
            if st == "base":
                Cn[base_set].setdefault(NAME[mem], {})[tier] = _entry(e["values"], tier)
            else:
                Cn[b_set(st.split()[-1])].setdefault(NAME.get(mem, mem), {})[tier] = _entry(e["values"], tier)
    # near-copies: the composites' base set
    A["near_copies"] = {m: {base_set: A["composites"][m][base_set]} for m in ("uncensored", "censored")}
    # one informative, fractional, shared errors
    sr = load(structures)["answers"]
    spec = {"one_informative": ("S_i", None), "fractional": (None, FRAC_NAME), "shared_errors": (None, NAME)}
    for k, e in sr.items():
        tier, st, mem = k.split(":")
        mode = "censored" if st.endswith("_censored") else "uncensored"
        st = st.replace("_censored", "")
        if st == "one_informative":
            sid, name = "S_i", "S_i"
        else:
            names = spec[st][1]
            sid, name = _set_id(names[c] for c in comps), names[mem]
        A.setdefault(st, {}).setdefault(mode, {}).setdefault(sid, {}).setdefault(name, {})[tier] = \
            _entry(e["values"], tier, closed_form=(st == "shared_errors" and tier == "linear" and mode == "uncensored"))
    unsettled = [f"{st}/{m}/{sid}/{mem}/{t}" for st, ms in A.items() for m, ss in ms.items() for sid, mm in ss.items()
                 for mem, tt in mm.items() for t, e in tt.items() if e["side"] == "unsettled"]
    allf = json.load(open(out)) if os.path.exists(out) else {}
    allf["_floors"] = FLOORS
    allf[gauge] = {"answers": A, "unsettled": unsettled}
    with open(out, "w") as f:
        json.dump(allf, f, indent=1, sort_keys=True)
    return allf[gauge]


# ------------------------------------------------------------------ the correct sets (Markov boundaries with the floor)
#
# A set K of the formulations offered is correct when the formulations outside it, taken together, add less than
# the floor given it, and no member can be removed without breaking this (C11; Pearl, 1988; Statnikov et al., 2013).
# Every formulation outside the members is a function of the members (the composite) or the members times noise
# independent of everything else (R1, R2, the near-copy), so given the members it adds nothing, and what everything
# outside K adds jointly is f(K) = what the members not in K add jointly given K. K is correct when f(K) < floor and
# f(K - {m}) >= floor for every m in K (single removals suffice, f being non-increasing as K grows). f is known from
# the contributions for the sets that leave one part undetermined (a member's contribution given the other members
# of its set), is zero for a set that determines every member, and for a smaller set is bounded below by f of any
# larger set (the chain rule on the information scale; on the linear scale 1 - R^2 multiplies; on the nonlinear
# scale the share left by the larger set's conditional mean is the smaller) . A case the bounds leave open is
# reported, to be computed.

def correct_sets(answers: dict, structure: str, mode: str, tier: str) -> dict:
    """{'correct': [sorted member lists], 'open': [descriptions]} for one structure, mode and tier of a basin's
    known answers (the 'answers' entry collect_answers writes). Considers the members, the composite and, for the
    noisy formulations (R1, R2, the near-copy), the sets with one of them in place of a member, which are open
    unless their source member is below the floor, when the noisy formulation can be removed."""
    from itertools import combinations
    floor = FLOORS[tier]
    A = answers[structure][mode]
    sets = [set(k.split(",")) for k in A]
    members = sorted(set().union(*[s - {"B"} for s in sets]))
    universe = sorted(set().union(*sets))
    det = lambda K: any(set(k.split(",")) <= K for k in A)       # K determines every member
    f, f_tol = {}, {}
    for k, mm in A.items():                               # f(set minus m) = m's contribution given the rest
        S = set(k.split(","))
        for m, tt in mm.items():
            if tier in tt:
                K = frozenset(S - {m})
                f[K], f_tol[K] = tt[tier]["value"], tt[tier]["tolerance"]

    def f_of(K):
        """(value, tolerance, exact): exact if known, else a lower bound from the known supersets."""
        K = frozenset(K)
        if det(K):
            return 0.0, 0.0, True
        if K in f:
            return f[K], f_tol[K], True
        sup = [(f[J], f_tol[J]) for J in f if K < J]
        if not sup:
            return 0.0, 0.0, False
        v, t = max(sup)
        return v, t, False

    def below(K):        # True / False / None (open)
        v, t, exact = f_of(K)
        if exact:
            return bool(v + 3 * t < floor) if (v + 3 * t < floor or v - 3 * t > floor) else None
        return False if v - 3 * t > floor else None

    def at_least(K):
        if len(K) == 0:
            return True                                    # the members' total information exceeds the floor
        b = below(K)
        return None if b is None else (not b)

    correct, open_ = [], []
    for r in range(1, len(universe) + 1):
        for K in combinations(universe, r):
            K = set(K)
            c1 = below(K)
            if c1 is False:
                continue
            c2 = [at_least(K - {m}) for m in K]
            if False in c2:
                continue
            if c1 is None or None in c2:
                open_.append(f"{sorted(K)}: " + ("f(K) open" if c1 is None else "a removal open"))
            else:
                correct.append(sorted(K))
    # the noisy formulations in a member's place: removable when the source is below the floor
    first = next((m for m in ("S_s", "C_s", "S_i") if m in members), None)   # R1's source (fs_structures)
    noisy = {"R1": [first] if first else [], "R2": list(members)}
    if structure == "near_copies":
        noisy["S_i_copy"] = ["S_i"]
    for nf, src in noisy.items():
        for K in correct + [sorted(set(universe) - {x}) for x in universe]:
            for s_ in src:
                if s_ not in K:
                    continue
                Kn = set(K) - {s_} | {nf}
                if at_least(set(K) - {s_}) is False:
                    continue                               # the source adds nothing material: nf is removable
                open_.append(f"{sorted(Kn)}: {nf} in {s_}'s place")
    return {"correct": correct, "open": sorted(set(open_))}


# ------------------------------------------------------------------ joint contributions given one member, censored
#
# f({g}) for the base set's member g under censoring: what the other two members, both censored, add jointly about
# the censored observations given g uncensored and the time of year. Free-form: H(O* | S_g) - H(O* | S_g, S_a*,
# S_b*), the second term over the four combinations of each censored member being above its threshold (its value
# known) or at it (its posterior from the copies' distribution function), the members independent. Linear: the
# squared multiple partial correlation of O* with (S_a*, S_b*) given S_g, the calendar day and the true censored
# means E[O* | S_g, d] and E[S_k* | S_g, d] (the latter functions of the day alone, the members being independent);
# with S_a*, S_b* uncorrelated with each other and with S_g, it is sum_k Cov(O*, S_k*)^2 / Var(S_k*) over the
# residual variance of O* given S_g and E[O* | S_g, d] (pooled over the days).

def censored_joint_given_one(par, given: str = "inter", h: float = 0.02, n_nodes: int = 10, n_above: int = 8,
                             n_grid: int = 64, n_days: int = 12, du_frac: float = 1 / 12,
                             quantile: float = CENSORING_QUANTILE, days=None, raw: bool = False):
    """{'free_form': nats, 'linear': R^2}: f({given}) for the base set under censoring (see above)."""
    import itertools
    _require_no_floor(par)
    L = _Lattices(par, h)
    C = _Censored(par, L)
    comps = L.comps
    others = [c for c in comps if c != given]
    sd = par["obs_sd"] / 2.0
    du = sd * du_frac
    thr = censoring_thresholds(par, L, quantile)
    days = _days(n_days) if days is None else np.asarray(days)
    prior = {c: (L.lat[c][1], L.lat[c][2]) for c in comps}
    wg, ng, _ = C.above_nodes(given, None, n_nodes)
    x_f, w_f = C._measure()
    nodes = _grid_nodes(L, n_grid)
    G = {c: [_place(*L.posterior(c, y), h) for y in nodes] for c in comps}
    P = {c: _place(*prior[c], h) for c in comps}
    lo, hi = _sum_range(L, h)
    n_abs = np.arange(lo, hi + 1)
    I_f = _interp_matrix(nodes, x_f)
    EY, EY2 = float(w_f @ x_f), float(w_f @ x_f ** 2)
    H, lin = [], {"vO": 0.0, "cw": np.zeros((2, 2)), "cwo": np.zeros(2), "cc": 0.0}
    for d in days:
        m, s_ = par["m"][d], par["s"][d]
        rho, tau, cut = m / s_, thr["O"] / s_, np.log(thr["O"] / s_)
        c_S = (thr["S"] - m) / s_
        Fc = L.FY_exact(c_S)
        regions = {}
        for k in others:
            bl = C.below(k, c_S)
            wa, above, _ = C.above_nodes(k, c_S, n_above)
            regions[k] = ([(Fc, bl)] if bl is not None else []) + [(w_, (q, v)) for w_, (_, q, v) in zip(wa, above)]
        H0 = H1 = 0.0
        for w_g, (_, qg, vg) in zip(wg, ng):
            q0, v0 = _sum_mixture([(None, qg, vg)] + [(None, *prior[k]) for k in others])
            H0 += w_g * _mixed_entropy_log(q0, rho + v0, sd, du, cut)
            for (wa_, pa_), (wb_, pb_) in itertools.product(regions[others[0]], regions[others[1]]):
                q1, v1 = _sum_mixture([(None, qg, vg), (None, *pa_), (None, *pb_)])
                H1 += w_g * wa_ * wb_ * _mixed_entropy_log(q1, rho + v1, sd, du, cut)
        H.append(H0 - H1)
        # linear: within the day, in units of s
        A_ = np.maximum(rho + n_abs * h, 1e-300)
        za = (np.log(tau / A_) + sd * sd / 2) / sd
        phi = tau * norm.cdf(za) + A_ * norm.cdf(sd - za)
        Phi = lambda o, g: (o, np.correlate(phi, g, mode="valid"))

        def Mv(o_, g_, Pk):
            ok, cor = Pk
            st = o_ + ok - lo
            return float(g_ @ cor[st:st + g_.size])

        EO, EO2 = _censored_moments(w_f, x_f, rho, tau, sd)
        gpp = np.convolve(P[others[0]][1], P[others[1]][1])
        opp = P[others[0]][0] + P[others[1]][0]
        gO = np.array([Mv(opp, gpp, Phi(*G[given][k])) for k in range(len(nodes))])      # E[O* | S_g] at the nodes
        gOf = I_f @ gO
        EgO, EgO2, EgOY = float(w_f @ gOf), float(w_f @ gOf ** 2), float(w_f @ (gOf * x_f))
        cw = np.array([[EY2 - EY ** 2, EgOY - EY * EgO], [EgOY - EY * EgO, EgO2 - EgO ** 2]])
        cwo = np.array([EgOY - EY * EgO, EgO2 - EgO ** 2])
        cc = 0.0
        xa1, wa1 = _above(L.ys, L.Fy, c_S, 1, L.FY_exact)
        for k in others:
            rest = [c for c in comps if c != k]
            gr = np.convolve(P[rest[0]][1], P[rest[1]][1])
            orr = P[rest[0]][0] + P[rest[1]][0]
            up = np.unique(np.concatenate([[max(c_S, nodes[0])], nodes[nodes > c_S]]))
            mk = np.array([Mv(orr, gr, Phi(*_place(*L.posterior(k, y), h))) for y in up])
            bl = C.below(k, c_S)
            E_CO = float(wa1 @ ((rho + xa1) * (_interp_matrix(up, xa1) @ mk)))
            if bl is not None:
                E_CO += Fc * (rho + c_S) * Mv(orr, gr, Phi(*_place(*bl, h)))
            cst = np.maximum(rho + x_f, rho + c_S)
            E_C, E_C2 = float(w_f @ cst), float(w_f @ cst ** 2)
            lin.setdefault(f"cov_{k}", 0.0)
            lin.setdefault(f"var_{k}", 0.0)
            lin[f"cov_{k}"] += s_ * s_ * (E_CO - E_C * EO)
            lin[f"var_{k}"] += s_ * s_ * (E_C2 - E_C ** 2)
        lin["vO"] += s_ * s_ * (EO2 - EO ** 2)
        lin["cw"] += s_ * s_ * cw
        lin["cwo"] += s_ * s_ * cwo
    if raw:
        return {"ff": list(map(float, H)), "lin": lin}
    return _joint_answers({"ff": list(map(float, H)), "lin": lin}, others)


def _joint_answers(r, others, censored_mean: bool = True):
    lin = r["lin"]
    k = slice(None) if censored_mean else slice(0, 1)          # (S_g, E[O* | S_g, d]) or S_g alone
    cw, cwo = lin["cw"][k, k], lin["cwo"][k]
    resid = lin["vO"] - cwo @ np.linalg.solve(cw, cwo)
    R2 = sum(lin[f"cov_{k}"] ** 2 / lin[f"var_{k}"] for k in others) / resid
    return {"free_form": float(np.mean(r["ff"])), "linear": float(R2)}


# ------------------------------------------------------------------ the near-copy
#
# The near-copy is S_i's flow times a lognormal error of mean one, log standard deviation sigma (fs_structures), so
# on the analysis scale (the square root) copy = S_i * omega, log omega ~ N(-sigma^2 / 4, (sigma / 2)^2). In units
# of s, copy / s = (rho + Y_i) omega: given the copy's value, Y_i's posterior is proportional to
# f_Y(y) phi((log(copy / s) - log(rho + y) + sigma^2 / 4) / (sigma / 2)), on a fine local grid of y. The copy is
# independent of the other specialists. Two sets matter for the correct sets: K1 = {copy, S_s, S_b} (what S_i
# adds) and K2 = {copy, S_b} (what S_s and S_i add jointly).
# Linear, uncensored: closed form from the covariances (E omega, E omega^2 exact). Nonlinear, uncensored: the
# conditional mean is additive in the components' posterior means, so the shares need only E[Var(mu_i(Y_i) | copy)]
# and the posterior second moments A_k. Free-form, uncensored: bounded above by I(X_i; Y_i | copy), since given the
# copy and the other specialists S_i bears on O only through X_i (data-processing inequality, Cover and Thomas,
# 2006, section 2.8); for K2, plus S_s's own contribution given S_i and S_b. Under censoring, the free-form
# contributions are bounded by the uncensored ones (O* and S_k* are functions of O and S_k).

def _copy_posterior_y(T: "_SharedTables", rho, u, sa, mua, n=41, width=8.0):
    """(y grid, weights) of Y_i given log(copy / s) = u."""
    y0 = np.exp(u - mua) - rho
    half = width * sa * (rho + max(y0, T.y[0])) + 1e-9
    y = np.linspace(max(y0 - half, T.y[0]), min(y0 + half, T.y[-1]), n)
    lw = T.logf(y) - 0.5 * ((u - np.log(np.maximum(rho + y, 1e-300)) - mua) / sa) ** 2
    w = np.exp(lw - lw.max())
    return y, w / w.sum()


def near_copy_answers(par, copy_sd: float, h: float = 0.02, n_y: int = 32, n_zeta: int = 16,
                      rho_nodes: int = 4) -> dict:
    """{tier: {'K1': value, 'K2': value}} uncensored; the free-form values are upper bounds ('bound': True)."""
    _require_no_floor(par)
    T = _SharedTables(par, h, step=h / 2)
    L = T.L
    C = _Censored(par, L)
    sa, mua = copy_sd / 2.0, -copy_sd ** 2 / 4.0
    Ew, Ew2 = np.exp(mua + sa ** 2 / 2), np.exp(2 * mua + 2 * sa ** 2)
    w = par["shares"]
    s2, vo = par["s"] ** 2, _var_obs(par)
    rho_d = par["m"] / par["s"]
    # linear: per day covariance of (O, S_s, S_i, S_b, copy) in units of s, pooled
    cov = np.zeros((5, 5))
    for rho, sq, v in zip(rho_d, s2, vo):
        c = np.zeros((5, 5))
        c[0, 0] = v / sq
        for a, k in enumerate(("fast", "inter", "base"), start=1):
            c[0, a] = c[a, 0] = w[k]
            c[a, a] = 1.0
        c[0, 4] = c[4, 0] = Ew * w["inter"]
        c[2, 4] = c[4, 2] = Ew
        c[4, 4] = Ew2 * (rho ** 2 + 1) - Ew ** 2 * rho ** 2
        cov += sq * c
    out = {"linear": {"K1": _partial_r2(cov, 0, 2, [4, 1, 3])}}
    # K2: multiple partial R^2 of O on (S_s, S_i) given (copy, S_b)
    g = [4, 3]
    def resid(a, b):
        return cov[np.ix_(a, b)] - cov[np.ix_(a, g)] @ np.linalg.solve(cov[np.ix_(g, g)], cov[np.ix_(g, b)])
    rO, rX, rXX = resid([0], [0])[0, 0], resid([0], [1, 2])[0], resid([1, 2], [1, 2])
    out["linear"]["K2"] = float(rX @ np.linalg.solve(rXX, rX) / rO)
    # nonlinear and the free-form bound: per rho node (Chebyshev, as free_form_base), over the copy's distribution
    x_f, w_f = C._measure()
    A = {k: float(w_f @ T.mean(k, x_f) ** 2) for k in L.comps}
    t, wt = _gl01(n_y)
    t, wt = 1 - (1 - t) ** 3, wt * 3 * (1 - t) ** 2     # nodes gathered in the upper tail, where the local
    yq = np.interp(t, L.Fy, L.ys)                         # variance grows
    z, wz = np.polynomial.hermite_e.hermegauss(n_zeta)
    wz = wz / wz.sum()
    _, px, vx = L.lat["inter"]

    def ent(q):
        q = q[q > 0]
        return float(-np.sum(q * np.log(q / h)))

    a_, b_ = float(rho_d.min()), float(rho_d.max())
    rn = 1 if b_ - a_ < 1e-9 else rho_nodes
    xs = np.array([0.5 * (a_ + b_)]) if rn == 1 else \
        0.5 * (a_ + b_) + 0.5 * (b_ - a_) * np.cos(np.pi * (np.arange(rn) + 0.5) / rn)
    EV, B1 = np.zeros(rn), np.zeros(rn)
    Hy = 0.0
    for yv, wy in zip(yq, wt):
        Hy += wy * ent(L.posterior("inter", yv)[0])
    for r, rho in enumerate(xs):
        for yv, wy in zip(yq, wt):
            for zz, wzz in zip(z, wz):
                u = np.log(rho + yv) + mua + sa * zz
                yg, pg = _copy_posterior_y(T, rho, u, sa, mua)
                mu = T.mean("inter", yg)
                EV[r] += wy * wzz * float(pg @ (mu - pg @ mu) ** 2)
                qmix = np.zeros(vx.size)
                for yy, pp in zip(yg, pg):
                    if pp < 1e-12:
                        continue
                    qq = px * T.L._fE_table("inter")(yy - vx)
                    qmix += pp * qq / qq.sum()
                B1[r] += wy * wzz * ent(qmix)
        B1[r] -= Hy
    fit = (lambda v: np.full(rho_d.size, v[0])) if rn == 1 else \
        (lambda v: np.polynomial.chebyshev.Chebyshev.fit(xs, v, rn - 1, domain=[a_, b_])(rho_d))
    EVd, B1d = fit(EV), fit(B1)
    nu2 = A["inter"] - EVd
    out["nonlinear"] = {
        "K1": float(np.sum(s2 * EVd) / np.sum(vo - s2 * (A["fast"] + A["base"] + nu2))),
        "K2": float(np.sum(s2 * (A["fast"] + EVd)) / np.sum(vo - s2 * (A["base"] + nu2)))}
    out["free_form_bound"] = {"K1": float(np.mean(B1d))}
    return out


def near_copy_free_form(par, copy_sd: float, h: float = 0.02, n_nodes: int = 8, n_zeta: int = 8,
                        rho_nodes: int = 2, du_frac: float = 1 / 12) -> dict:
    """{'K1': I(O; S_i | copy, S_s, S_b), 'K2': I(O; S_s, S_i | copy, S_b)} in nats, uncensored, exactly:
    h(log O | K) - h(log O | S), the copy's information about X_i a mixture over Y_i's posterior given the copy,
    averaged over Y_i (equal steps of probability), the copy's error (Gauss-Hermite) and the other specialists."""
    import itertools
    _require_no_floor(par)
    T = _SharedTables(par, h, step=h / 2)
    L = T.L
    C = _Censored(par, L)
    sd = par["obs_sd"] / 2.0
    du = sd * du_frac
    sa, mua = copy_sd / 2.0, -copy_sd ** 2 / 4.0
    wq, nd, _ = C.above_nodes("inter", None, n_nodes)
    yq = np.array([y for y, _, _ in nd])
    post = {c: [L.posterior(c, y) for y in yq] for c in L.comps}
    prior = {c: (L.lat[c][1], L.lat[c][2]) for c in L.comps}
    z, wz = np.polynomial.hermite_e.hermegauss(n_zeta)
    wz = wz / wz.sum()
    _, px, vx = L.lat["inter"]
    rho_d = par["m"] / par["s"]
    a_, b_ = float(rho_d.min()), float(rho_d.max())
    rn = 1 if b_ - a_ < 1e-9 else rho_nodes
    xs = np.array([0.5 * (a_ + b_)]) if rn == 1 else \
        0.5 * (a_ + b_) + 0.5 * (b_ - a_) * np.cos(np.pi * (np.arange(rn) + 0.5) / rn)
    out = {"K1": np.zeros(rn), "K2": np.zeros(rn)}
    for r, rho in enumerate(xs):
        Hs = 0.0                                          # h(log O | S)
        for (wa, ia), (wb, ib), (wc, ic) in itertools.product(zip(wq, range(n_nodes)), repeat=3):
            q, v = _sum_mixture([(None, *post["fast"][ia]), (None, *post["inter"][ib]), (None, *post["base"][ic])])
            Hs += wa * wb * wc * _entropy_log(q, rho + v, sd, du)
        H1 = H2 = 0.0
        for (wy, iy), (wzz, zz) in itertools.product(zip(wq, range(n_nodes)), zip(wz, z)):
            u = np.log(rho + yq[iy]) + mua + sa * zz
            yg, pg = _copy_posterior_y(T, rho, u, sa, mua)
            qmix = np.zeros(vx.size)
            for yy, pp in zip(yg, pg):
                if pp < 1e-12:
                    continue
                qq = px * T.L._fE_table("inter")(yy - vx)
                qmix += pp * qq / qq.sum()
            ci = (None, qmix, vx)
            for wb, ib in zip(wq, range(n_nodes)):
                q, v = _sum_mixture([ci, (None, *post["base"][ib]), (None, *prior["fast"])])
                H2 += wy * wzz * wb * _entropy_log(q, rho + v, sd, du)
                for wa, ia in zip(wq, range(n_nodes)):
                    q, v = _sum_mixture([ci, (None, *post["base"][ib]), (None, *post["fast"][ia])])
                    H1 += wy * wzz * wb * wa * _entropy_log(q, rho + v, sd, du)
        out["K1"][r], out["K2"][r] = H1 - Hs, H2 - Hs
    fit = (lambda v: float(v[0])) if rn == 1 else \
        (lambda v: float(np.mean(np.polynomial.chebyshev.Chebyshev.fit(xs, v, rn - 1, domain=[a_, b_])(rho_d))))
    return {k: fit(v) for k, v in out.items()}


# ------------------------------------------------------------------ the near-copy, censored: nonlinear tier
#
# For a conditioning set K made of the copy (uncensored) and some specialists (uncensored), with the other
# specialists censored: share = E[(M1 - M0)^2] / E[(O* - M0)^2], M0 = E[O* | K, d], M1 = E[O* | K, outside*, d].
# Each day, the base set's conditional mean of O* is computed on a grid of states for each specialist: its value at
# a node, at its threshold (its below-posterior), or unobserved (its prior); Mt[s, i, b] (n + 2 states each). Given
# the copy, S_i's state is a mixture over its posterior given the copy (a narrow local grid, interpolated linearly
# along the node axis). Squares over the specialists other than S_i are integrated exactly through the hat
# functions' Gram matrices (truncated above the threshold for a censored member's value states, plus the mass at
# the threshold); S_i's true value and the copy's error are integrated by quadrature, split at S_i's threshold,
# over terms that are local in S_i. E[M0^2] = E[M_K,i^2] (Gram, exact) - E[Var(M_K,i(Y_i) | copy, K)] (local).

def near_copy_censored_nonlinear(par, copy_sd: float, K_members=("fast", "base"), h: float = 0.02,
                                 n_grid: int = 32, n_band: int = 12, n_y: int = 12, n_zeta: int = 8,
                                 n_days: int = 12, quantile: float = CENSORING_QUANTILE, days=None,
                                 raw: bool = False):
    """The nonlinear share of the censored specialists not in K (S_i always among them), given the copy, the
    specialists in K_members (uncensored) and the time of year."""
    _require_no_floor(par)
    T = _SharedTables(par, h, step=h / 2)
    L = T.L
    C = _Censored(par, L)
    comps = list(L.comps)                                  # fast, inter, base
    sd = par["obs_sd"] / 2.0
    sa, mua = copy_sd / 2.0, -copy_sd ** 2 / 4.0
    thr = censoring_thresholds(par, L, quantile)
    days = _days(n_days) if days is None else np.asarray(days)
    x_f, w_f = C._measure()
    nodes = _grid_nodes(L, n_grid)
    if n_band:
        co = np.concatenate([(thr["S"] - par["m"]) / par["s"], (thr["O"] - par["m"]) / par["s"]])
        nodes = np.unique(np.clip(np.concatenate([nodes, np.linspace(co.min() - 0.3, co.max() + 0.3, n_band)]),
                                  nodes[0], nodes[-1]))
    n = len(nodes)
    Gfull = _gram(nodes, x_f, w_f)
    u1 = Gfull.sum(axis=1)
    lo, hi = _sum_range(L, h)
    n_abs = np.arange(lo, hi + 1)
    Gp = {c: [_place(*L.posterior(c, y), h) for y in nodes] for c in comps}
    Pp = {c: _place(L.lat[c][1], L.lat[c][2], h) for c in comps}
    zq, wzq = np.polynomial.hermite_e.hermegauss(n_zeta)
    wzq = wzq / wzq.sum()
    outside = [c for c in comps if c not in K_members]
    num_t = den_t = 0.0
    for d in days:
        m, s_ = par["m"][d], par["s"][d]
        rho, tau = m / s_, thr["O"] / s_
        c = (thr["S"] - m) / s_
        Fc = L.FY_exact(c)
        A_ = np.maximum(rho + n_abs * h, 1e-300)
        za = (np.log(tau / A_) + sd * sd / 2) / sd
        phi = tau * norm.cdf(za) + A_ * norm.cdf(sd - za)
        EO, EO2 = _censored_moments(w_f, x_f, rho, tau, sd)
        # the states of each specialist: n node posteriors, its below-posterior, its prior
        states = {}
        for k in comps:
            bl = C.below(k, c)
            states[k] = Gp[k] + [_place(*bl, h) if bl is not None else Pp[k], Pp[k]]
        ns = n + 2
        PhiB = [(o, np.correlate(phi, g, mode="valid")) for o, g in states["base"]]
        Mt = np.zeros((ns, ns, ns))
        for a_, (oa, ga) in enumerate(states["fast"]):
            for b_, (ob, gb) in enumerate(states["inter"]):
                gab, oab = np.convolve(ga, gb), oa + ob
                for k_, (ok, cor) in enumerate(PhiB):
                    st = oab + ok - lo
                    Mt[a_, b_, k_] = float(gab @ cor[st:st + gab.size])
        BEL, PRI = n, n + 1
        # E[O*^2 | Y] on the value nodes, for E[Var(O* | Y)] (a bounded local quantity, integrated linearly)
        phi2 = tau ** 2 * norm.cdf(za) + A_ ** 2 * np.exp(sd * sd) * norm.cdf(2 * sd - za)
        Phi2B = [(o, np.correlate(phi2, g, mode="valid")) for o, g in states["base"][:n]]
        EVar = 0.0
        for a_, (oa, ga) in enumerate(states["fast"][:n]):
            for b_, (ob, gb) in enumerate(states["inter"][:n]):
                gab, oab = np.convolve(ga, gb), oa + ob
                for k_, (ok, cor) in enumerate(Phi2B):
                    st = oab + ok - lo
                    v2 = float(gab @ cor[st:st + gab.size]) - Mt[a_, b_, k_] ** 2
                    EVar += u1[a_] * u1[b_] * u1[k_] * v2
        # Gram matrices for the other specialists: a conditioning member (value nodes, full), a censored one (value
        # nodes above the threshold, plus the mass Fc at its below state)
        xa, wa = _above(L.ys, L.Fy, c, 1, L.FY_exact)
        Gab = _gram(nodes, xa, wa)

        def quad(D, axes_kind):
            """E over the other specialists of D^2, D indexed [s_state, b_state] (ns x ns)."""
            # build for each of fast/base a (ns x ns) Gram over states
            Gs = []
            for kind in axes_kind:
                G = np.zeros((ns, ns))
                if kind == "K":
                    G[:n, :n] = Gfull
                elif kind == "out":
                    G[:n, :n] = Gab
                    G[BEL, BEL] = Fc
                Gs.append(G)
            return float(np.einsum("ab,ac,bd,cd->", D, Gs[0], Gs[1], D))

        kinds = ["K" if k in K_members else "out" for k in ("fast", "base")]
        # M0 states for fast/base: value nodes if in K, prior if outside
        num = 0.0
        locvar = 0.0
        dev = 0.0
        for part, (plo, phi_) in (("below", (0.0, Fc)), ("above", (Fc, 1.0))):
            if phi_ <= plo:
                continue
            t, wt = _gl01(n_y)
            if part == "above":                                # gathered in the upper tail
                t, wt = 1 - (1 - t) ** 3, wt * 3 * (1 - t) ** 2
            uq = plo + (phi_ - plo) * t
            wq_ = wt * (phi_ - plo)
            for yv_u, wy in zip(uq, wq_):
                yi = float(np.interp(yv_u, L.Fy, L.ys))
                for zz, wz_ in zip(zq, wzq):
                    u = np.log(rho + yi) + mua + sa * zz
                    yg, pg = _copy_posterior_y(T, rho, u, sa, mua)
                    R = _interp_matrix(nodes, yg)              # (len(yg), n)
                    r0 = pg @ R                                 # M0's weights along S_i's node axis
                    if part == "above":
                        r1 = _interp_matrix(nodes, np.array([yi]))[0]
                    else:
                        kb = yg <= c
                        pb = pg * kb
                        r1 = (pb @ R) / pb.sum() if pb.sum() > 0 else r0
                    # M1 and M0 over the (fast, base) states
                    M1 = np.einsum("aib,i->ab", Mt[:, :n, :], r1)
                    M0full = np.einsum("aib,i->ab", Mt[:, :n, :], r0)
                    M0 = M0full.copy()
                    for ax, k in enumerate(("fast", "base")):
                        if k not in K_members:                  # M0 has that specialist at its prior
                            M0 = np.take(M0, [PRI], axis=ax).repeat(ns, axis=ax)
                    D = M1 - M0
                    num += wy * wz_ * quad(D, kinds)
                    # E[(M_full - M0)^2]: S_i at its true value, the outside members at their values
                    Df = np.einsum("aib,i->ab", Mt[:, :n, :], _interp_matrix(nodes, np.array([yi]))[0]) - M0
                    dev += wy * wz_ * quad(Df, ["K", "K"])
                    # local variance of M_K,i over S_i's posterior given the copy, for E[M0^2]
                    Mk = Mt[:, :n, :].copy()
                    for ax, k in enumerate(("fast", "base")):
                        if k not in K_members:
                            Mk = np.take(Mk, [PRI], axis=0 if ax == 0 else 2).repeat(ns, axis=0 if ax == 0 else 2)
                    vals = np.einsum("aib,gi->gab", Mk, R)          # (len(yg), ns, ns)
                    mean_ = np.einsum("g,gab->ab", pg, vals)
                    var_ = np.einsum("g,gab->ab", pg, (vals - mean_) ** 2)
                    Gs = [np.pad(Gfull, ((0, 2), (0, 2))) if kk == "K" else np.zeros((ns, ns)) for kk in kinds]
                    for ax, kk in enumerate(kinds):
                        if kk != "K":
                            Gs[ax][PRI, PRI] = 1.0
                    u_s = Gs[0].sum(axis=1)
                    u_b = Gs[1].sum(axis=1)
                    locvar += wy * wz_ * float(u_s @ var_ @ u_b)
        # E[M_K,i^2] exactly: Gram along S_i and the conditioning members, the outside members at their priors
        Mk = Mt[:, :n, :]
        sel = []
        for ax, k in enumerate(("fast", "base")):
            if k in K_members:
                sel.append(slice(0, n))
            else:
                sel.append([PRI])
        Mk = Mk[sel[0]][:, :, sel[1]]                          # (ns_s', n, ns_b')
        Gs_ = Gfull if "fast" in K_members else np.ones((1, 1))
        Gb_ = Gfull if "base" in K_members else np.ones((1, 1))
        # E[(O* - M0)^2] = E[Var(O* | Y)] + E[(M_full - M0)^2]: no difference of large second moments
        num_t += s_ * s_ * num
        den_t += s_ * s_ * (EVar + dev)
    if raw:
        return {"num": num_t, "den": den_t}
    return float(num_t / den_t)

if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Free-form known answers for C11's minimal sets, refined.")
    ap.add_argument("gauge")
    ap.add_argument("--out", default=None)
    ap.add_argument("--levels", type=int, default=None, help="how many ladder levels to run (default: all)")
    ap.add_argument("--censored", action="store_true", help="the censored base set, every tier, on every day")
    ap.add_argument("--workers", type=int, default=1, help="--censored: processes, the days split among them")
    ap.add_argument("--skip-base", action="store_true", help="--censored: only the sets with the composite")
    ap.add_argument("--collect", nargs=5, metavar=("UNCENSORED_FF", "CENSORED_BASE", "CENSORED_B",
                                                 "CENSORED_MOMENTS", "STRUCTURES"),
                    help="write the basin's known answers into the repository's file from these run outputs")
    ap.add_argument("--moments-only", action="store_true",
                    help="--censored: only the base set's and B's nonlinear and linear answers")
    ap.add_argument("--structures", nargs="?", const="", metavar="FS_SIZES_CSV",
                    help="the one-informative, fractional and shared-errors structures (sizes: the repository's "
                         "fs_sizes.csv unless a path is given)")
    args = ap.parse_args()
    if args.collect:
        res = collect_answers(args.gauge, *args.collect, out=args.out or KNOWN_ANSWERS)
        print("unsettled:", res["unsettled"] or "none")
        raise SystemExit(0)
    if args.out is None:
        ap.error("--out is required")
    if args.structures is not None:
        res = structures_ladder(args.gauge, args.structures or FS_SIZES, STRUCTURES_LADDER[:args.levels],
                                workers=args.workers)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1, default=float)
        for k, e in res["answers"].items():
            print(k, ["%.5f" % x for x in e["values"]])
        raise SystemExit(0)
    if args.censored:
        res = censored_ladder(args.gauge, CENSORED_LADDER[:args.levels], workers=args.workers,
                              skip_base=args.skip_base, moments_only=args.moments_only)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1, default=float)
        for k, e in res["answers"].items():
            print(k, ["%.5f" % x for x in e["values"]])
        raise SystemExit(0)
    res = free_form_ladder(args.gauge, FREE_FORM_LADDER[:args.levels])
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1, default=float)
    for k, e in res["contributions"].items():
        print(k, ["%.5f" % x for x in e["values"]], "aitken" if "aitken" in e else "", e.get("aitken", ""))

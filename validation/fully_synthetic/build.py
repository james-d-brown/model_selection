"""Building and checking the fully synthetic constructions (Appendix G, G.5.3) from the benchmark simulations.

A construction is built in these steps, each from the record (the benchmark file of the basin, see
validation/README.md, Data) and the construction's day maps:

1. Day maps. Each series' analysis-scale value (the square root of flow) on calendar day d is its seasonal mean plus
   its seasonal spread times the day's window of standardized values (+-15 days, pooled over the record's years;
   flowmap.DayMap). The seasons are cyclic P-splines with their smoothing chosen by leaving out water years
   (validation.synthetic.season_spline). The models' seasons come from the benchmark decade, the observations' from
   the full USGS record (CAMELS), so only the models' day maps can be rebuilt from the benchmark file alone
   (check_day_maps).
2. Same-day structure. Each day's score correlations, in the factor form of construction.py, fitted by least squares
   on the analysis scale through the exact Hermite map of the day maps (Grigoriu 1995) to the record's windowed
   correlations of season-standardized square-root flows, smoothed over the year by 3 harmonics of Fisher z
   (fit_sameday; in the basin with zero flow, the analysis-scale correlations come from one-day simulation,
   fit_sameday_censored). Each model's own error keeps at least the own-variance floor: the largest floor that leaves
   every member-pair target within the day maps' reach attainable (floor_rule), raised where needed to the smallest
   floor at which the known answers meet their tolerances under refinement (tolerance_change; 0.001 in 12447390 and
   11124500).
3. Transition. Each day's periodic lag-one transition A_d = M0(d)^1/2 K_d M0(d-1)^-1/2, K_d = G (I + G'G)^-1/2, fitted
   by least squares through the Hermite map to the record's analysis-scale lag-1 correlations (and, for a series with
   zero flow, its dry-to-dry persistence, exact through the bivariate normal; fit_transition).
4. Nulls. R1's and R2's noise sizes, so that each null has the same analysis-scale correlation with what it copies
   as G.5.3's multiplicative gamma noise gives (calibrate_nulls).

  python -m validation.fully_synthetic.build check --bench DIR [--usgs CAMELS] [--basins ...]
                                                   [--steps maps floor sameday transition nulls]

check rebuilds each step from the committed construction and the record and reports how far the result is from the
committed one.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats

from validation.fully_synthetic import construction as CN

HALF = 15                 # the windows' half-width (days), as the day maps
K_HERMITE = 60            # Hermite terms of the analysis-scale correlation map
HARMONICS = 3             # the same-day targets' seasonal smoothing (Fisher z, least squares)
SMOOTH = 0.3              # weight of each score correlation's change from the previous day's fit
MIN_FLOOR = 0.001         # the smallest own-variance floor verified to keep the answers within their tolerances


# ------------------------------------------------------------------------------------------------------ the record
def read_record(bench, g, names):
    import xarray as xr
    df = xr.open_dataset(os.path.join(bench, f"{g}_benchmark_models.nc")).to_dataframe()
    df.index = pd.to_datetime(df.index)
    return df[names].dropna()


def _standardized(df):
    from validation.synthetic.season_spline import standardized
    day = CN.calendar_day(df.index)
    wy = df.index.year.to_numpy() + (df.index.month.to_numpy() >= 10)
    y = np.sqrt(np.clip(df.to_numpy(float), 0, None))
    return np.column_stack([standardized(y[:, i], day, wy) for i in range(y.shape[1])]), day


def _window(day, d):
    return np.abs(((day - d + 182) % 365) - 182) <= HALF


def record_targets(bench, con):
    """(365, m, m) windowed Pearson correlations of the record's season-standardized square-root flows."""
    U, day = _standardized(read_record(bench, con.g, con.names))
    return np.array([np.corrcoef(U[_window(day, d)].T) for d in range(365)])


def record_lag1(bench, con):
    """(365, m, m): T1[d][i, j] = correlation of series i on day t with series j on day t - 1, t within +-15 days of d."""
    U, day = _standardized(read_record(bench, con.g, con.names))
    m = U.shape[1]
    T1 = np.zeros((365, m, m))
    for d in range(365):
        idx = np.where(_window(day[1:], d))[0] + 1
        a, b = U[idx], U[idx - 1]
        a, b = (a - a.mean(0)) / a.std(0), (b - b.mean(0)) / b.std(0)
        T1[d] = a.T @ b / len(a)
    return T1


def record_dry_lag1(bench, con, min_p0=0.01):
    """For each series with zero flow: the record's lag-1 correlation of the dry indicator between day d - 1 and day d
    (pairs whose day t lies within +-15 days of d); NaN where the construction's zero share is below min_p0 on either
    day. Returns (365, m) and the columns of the series with zero flow."""
    df = read_record(bench, con.g, con.names)
    day = CN.calendar_day(df.index)
    D = (df.to_numpy(float) <= 0).astype(float)
    cols = [i for i, n in enumerate(con.names) if np.asarray(con.pzero[n]).max() > 0]
    out = np.full((365, len(con.names)), np.nan)
    for d in range(365):
        idx = np.where(_window(day[1:], d))[0] + 1
        for i in cols:
            p_d, p_p = con.pzero[con.names[i]][d], con.pzero[con.names[i]][(d - 1) % 365]
            if min(p_d, p_p) < min_p0:
                continue
            a, b = D[idx, i], D[idx - 1, i]
            if a.std() > 0 and b.std() > 0:
                out[d, i] = np.corrcoef(a, b)[0, 1]
    return out, cols


def smooth_targets(R, K=HARMONICS):
    """Each pair's windowed correlation smoothed over the year: Fisher z fitted by K harmonics."""
    d = np.arange(365)
    X = np.column_stack([np.ones(365)] + [f(2 * np.pi * h * d / 365) for h in range(1, K + 1) for f in (np.cos, np.sin)])
    z = np.arctanh(np.clip(R, -0.999, 0.999))
    m = R.shape[1]
    out = np.array(R)
    for i in range(m):
        for j in range(i + 1, m):
            beta = np.linalg.lstsq(X, z[:, i, j], rcond=None)[0]
            out[:, i, j] = out[:, j, i] = np.tanh(X @ beta)
    return out


# ---------------------------------------------------------------------------------------- the analysis-scale map
def _hermite_basis(K, n):
    z = np.linspace(-8.5, 8.5, n)
    w = stats.norm.pdf(z) * (z[1] - z[0])
    He = np.zeros((K + 1, n))
    He[0], He[1] = 1, z
    for k in range(1, K):                                   # normalized Hermite polynomials, stable recurrence
        He[k + 1] = (z * He[k] - math.sqrt(k) * He[k - 1]) / math.sqrt(k + 1)
    return z, w, He


def hermite_coefficients(con, K=K_HERMITE, n=8001):
    """c[i, d, k] = E[h_id(Z) He_k(Z)] / sqrt(k!) for k = 1..K and each day's exact standard deviation sd[i, d], for
    series whose value is a function of one normal score through its day map. The analysis-scale correlation of
    series i on day d and series j on day d' at score correlation rho is sum_k c[i,d,k] c[j,d',k] rho^k / (sd sd)."""
    z, w, He = _hermite_basis(K, n)
    m = len(con.names)
    c, sd = np.zeros((m, 365, K)), np.zeros((m, 365))
    for i, nm in enumerate(con.names):
        for d in range(365):
            y = con.daymap(nm, d).value(stats.norm.cdf(z), sf=stats.norm.sf(z))
            mu = np.sum(w * y)
            sd[i, d] = math.sqrt(max(np.sum(w * (y - mu) ** 2), 1e-12))
            c[i, d] = He[1:] @ (w * y)
    return c, sd


def hermite_censored(con, K=K_HERMITE, n=8001):
    """hermite_coefficients for series with zero flow: on day d the value is 0 where the score is below
    Phi^-1(p0_d) and the wet-day map at (Phi(z) - p0_d) / (1 - p0_d) above it (construction.flows)."""
    z, w, He = _hermite_basis(K, n)
    m = len(con.names)
    c, sd = np.zeros((m, 365, K)), np.zeros((m, 365))
    P, Sf = stats.norm.cdf(z), stats.norm.sf(z)
    for i, nm in enumerate(con.names):
        for d in range(365):
            p0 = float(con.pzero[nm][d])
            if p0 > 0:
                y = np.zeros(n)
                wet = P >= p0
                y[wet] = con.daymap(nm, d).value(np.clip((P[wet] - p0) / (1 - p0), 0, 1), sf=Sf[wet] / (1 - p0))
            else:
                y = con.daymap(nm, d).value(P, sf=Sf)
            mu = np.sum(w * y)
            sd[i, d] = math.sqrt(max(np.sum(w * (y - mu) ** 2), 1e-12))
            c[i, d] = He[1:] @ (w * y)
    return c, sd


def coefficients(con):
    return hermite_coefficients(con) if con.kind == "gaussian" else hermite_censored(con)


def model_analysis(c, sd, C):
    """(365, m, m) analysis-scale correlations implied by score correlations C (365, m, m)."""
    k = np.arange(1, c.shape[2] + 1)
    G = np.einsum("idk,jdk,dijk->dij", c, c, np.clip(C, -0.999999, 0.999999)[..., None] ** k)
    out = G / (sd.T[:, :, None] * sd.T[:, None, :])
    for d in range(365):
        np.fill_diagonal(out[d], 1.0)
    return out


def invert(coef, target, K):
    """The score correlation rho in [-1, 1] with sum_k coef_k rho^k = target (increasing in rho), and whether the
    target lies beyond the map's reach (then rho is -1 or 1)."""
    f = lambda r: float(np.sum(coef * r ** K))
    if target >= f(1.0):
        return 1.0, True
    if target <= f(-1.0):
        return -1.0, True
    a, b = -1.0, 1.0
    for _ in range(60):
        mid = 0.5 * (a + b)
        a, b = (mid, b) if f(mid) < target else (a, mid)
    return 0.5 * (a + b), False


# -------------------------------------------------------------------------------------------- same-day structure
def rows(u, rmax):
    """Unconstrained (m - 1, q) -> rows of loadings with |r_j| < rmax (own error share above 1 - rmax^2)."""
    n = np.linalg.norm(u, axis=1, keepdims=True)
    return u * (rmax * np.tanh(n) / np.maximum(n, 1e-12))


def unrows(r, rmax):
    n = np.linalg.norm(r, axis=1, keepdims=True)
    t = np.clip(n / rmax, 0, 1 - 1e-9)
    return r * (np.arctanh(t) / np.maximum(t, 1e-12)) / rmax


def score_corr(r):
    """The scores' correlation matrix from the members' rows of loadings (the observations' score is the truth)."""
    m = r.shape[0] + 1
    C = np.eye(m)
    C[0, 1:] = C[1:, 0] = r[:, 0]
    C[1:, 1:] = r @ r.T
    np.fill_diagonal(C, 1.0)
    return C


def fit_day(c, sd, R, d, r0, iu, rmax, Cprev=None):
    k = np.arange(1, c.shape[2] + 1)
    S = np.outer(sd[:, d], sd[:, d])
    P = np.einsum("ik,jk->ijk", c[:, d], c[:, d])[iu] / S[iu][:, None]
    tgt = R[d][iu]

    def res(x):
        C = score_corr(rows(x.reshape(r0.shape), rmax))[iu]
        out = np.einsum("pk,pk->p", P, np.clip(C, -0.999999, 0.999999)[:, None] ** k) - tgt
        return out if Cprev is None else np.r_[out, SMOOTH * (C - Cprev[iu])]
    o = optimize.least_squares(res, unrows(r0, rmax).ravel(), method="trf", xtol=1e-12, ftol=1e-12, gtol=1e-12,
                               max_nfev=2000)
    return rows(o.x.reshape(r0.shape), rmax), o


def fit_sameday(bench, con, floor, log=print):
    """The perennial same-day structure at the own-variance floor, started from con's structure: each day by least
    squares (two passes round the year, the second smoothed towards the previous day's fit). Returns a copy of con
    with the new structure."""
    assert con.kind == "gaussian"
    rmax = math.sqrt(1 - floor)
    m = len(con.names)
    c, sd = hermite_coefficients(con)
    R = smooth_targets(record_targets(bench, con))
    a0, B0, psi0 = con.fit.day_params()
    s0 = np.sqrt(a0 ** 2 + np.sum(B0 ** 2, 2) + psi0)
    r_inst = np.concatenate([a0[..., None], B0], 2) / s0[..., None]
    iu = np.triu_indices(m, 1)
    rr = np.zeros_like(r_inst)
    for d in range(365):
        best = None
        for start in ((rr[d - 1] if d else r_inst[0]), r_inst[d]):
            r, o = fit_day(c, sd, R, d, start, iu, rmax)
            if best is None or o.cost < best[1].cost:
                best = (r, o)
        rr[d] = best[0]
    for sweep in range(2):
        for d in range(365):
            rr[d], _ = fit_day(c, sd, R, d, rr[d], iu, rmax, score_corr(rr[d - 1]))
    new = copy.deepcopy(con)
    new.fit = CN._Fit(dict(a=rr[..., 0], B=rr[..., 1:], psi=1 - np.sum(rr ** 2, 2)), con.kind, 0.0)
    new._owc = None
    gap = np.abs(model_analysis(c, sd, new.day_corr()[:, :m, :m]) - R)[:, iu[0], iu[1]]
    log(f"{con.g}: same-day structure at floor {floor}: analysis-scale gap to the targets mean {gap.mean():.4f}, "
        f"largest {gap.max():.4f}")
    return new


def simulated(con, draws, seed):
    """(365, m, m) windowed correlations of season-standardized square-root flows, from independent one-day draws."""
    rng = np.random.default_rng(seed)
    day = np.tile(np.arange(365), draws)
    m = len(con.names)
    keep = con.nulls
    con.nulls = None
    try:
        Z, wet = CN._scores(con, day, rng, record=False)
    finally:
        con.nulls = keep
    Q = con.flows(day, Z[:, :m], wet[:, :m], names=con.names)
    y = np.sqrt(np.clip(Q, 0, None)).reshape(draws, 365, m)
    y = (y - y.mean(0)) / np.maximum(y.std(0), 1e-12)
    S = np.einsum("ndi,ndj->dij", y, y) / draws
    out = np.zeros_like(S)
    for d in range(365):
        out[d] = S[_window(np.arange(365), d)].mean(0)
    return out


def refit_ls(con, Ct, floor):
    """The censored kind's factor structure closest to target score correlations Ct over all pairs (least squares,
    each day, started from the current structure), rows below sqrt(1 - floor)."""
    rmax = math.sqrt(1 - floor)
    a0, b0, Cg0, psi0 = con.fit._params()
    sd0 = np.sqrt(a0 ** 2 + b0 ** 2 + np.sum(Cg0 ** 2, 2) + psi0)
    r0 = np.concatenate([a0[..., None], b0[..., None], Cg0], 2) / sd0[..., None]
    m = r0.shape[1] + 1
    iu = np.triu_indices(m, 1)
    rr = np.zeros_like(r0)
    for d in range(365):
        res = lambda x: score_corr(rows(x.reshape(r0[d].shape), rmax))[iu] - Ct[d][iu]
        o = optimize.least_squares(res, unrows(np.clip(r0[d], -0.999 * rmax, 0.999 * rmax), rmax).ravel(),
                                   method="trf", xtol=1e-10, ftol=1e-10)
        rr[d] = rows(o.x.reshape(r0[d].shape), rmax)
    new = copy.deepcopy(con)
    z = dict(a=rr[..., 0], b=rr[..., 1], Cg=rr[..., 2:], psi=1 - np.sum(rr ** 2, 2), cs=con.fit.cs, b_dry=con.fit.b_dry)
    new.fit = CN._Fit(z, con.kind, con.w0)
    new._owc = None
    return new


def fit_sameday_censored(bench, con, floor, iters=6, draws=2000, damping=0.8, log=print):
    """The same-day structure of the basin with zero flow: each iteration moves every pair's score correlation by
    damping times its remaining gap on the analysis scale (the construction's one-day simulation against the record's
    targets, both smoothed over the year) and refits the structure (refit_ls)."""
    m = len(con.names)
    iu = np.triu_indices(m, 1)
    R = smooth_targets(record_targets(bench, con))
    cur = con
    for it in range(iters):
        Shat = smooth_targets(simulated(cur, draws, 100 + it))
        log(f"{con.g}: iteration {it}: analysis-scale gap mean {np.abs(Shat - R)[:, iu[0], iu[1]].mean():.4f}")
        Ct = np.array(cur.fit.corr()[:, :m, :m])
        Ct[:, iu[0], iu[1]] += damping * (R - Shat)[:, iu[0], iu[1]]
        Ct[:, iu[1], iu[0]] = Ct[:, iu[0], iu[1]]
        Ct = np.clip(Ct, -0.995, 0.995)
        for d in range(365):
            np.fill_diagonal(Ct[d], 1.0)
        cur = refit_ls(cur, Ct, floor)
    return cur


def floor_rule(bench, con):
    """The largest own-variance floor that leaves every member-pair target within the day maps' reach attainable:
    1 - the largest such target's score correlation (a member pair's score correlation is at most 1 - floor).
    Returns (floor, (day, member, member), the number of member-pair-days beyond the reach)."""
    m = len(con.names)
    c, sd = coefficients(con)
    K = np.arange(1, c.shape[2] + 1)
    R = smooth_targets(record_targets(bench, con))
    best, where, beyond = 0.0, None, 0
    for d in range(365):
        for i in range(1, m):
            for j in range(i + 1, m):
                r, out = invert(c[i, d] * c[j, d] / (sd[i, d] * sd[j, d]), R[d, i, j], K)
                if out:
                    beyond += 1
                elif r > best:
                    best, where = r, (d, con.names[i], con.names[j])
    return 1 - best, where, beyond


def tolerance_change(con, cases):
    """For each (candidate, given) case, the largest change of the linear and nonlinear answers (perennial basins)
    when the outer integration rule is refined from 240 to 480 nodes, as the answers' tolerance is confirmed."""
    from validation.fully_synthetic import answers as A
    names = con.series
    Cd = con.day_corr_all() if con.nulls else con.day_corr()
    maps = A.construction_maps1(con)
    out = []
    try:
        for cand, given in cases:
            ci, Zi = names.index(cand), [names.index(z) for z in given]
            A.set_outer_nodes(240)
            a = A.linear_nonlinear_exact2(Cd, maps, 0, ci, Zi)
            A.set_outer_nodes(480)
            b = A.linear_nonlinear_exact2(Cd, maps, 0, ci, Zi)
            out.append(max(abs(a[0] - b[0]), abs(a[1] - b[1])))
    finally:
        A.set_outer_nodes(240)
    return out


# ---------------------------------------------------------------------------------------------------- transition
def contraction(G):
    """K = G (I + G'G)^-1/2: every singular value below 1."""
    m = G.shape[0]
    w, V = np.linalg.eigh(np.eye(m) + G.T @ G)
    return G @ V @ np.diag(w ** -0.5) @ V.T


_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)


def bvn_lower(h, k, rho):
    """P(X <= h, Y <= k) for a standard bivariate normal with correlation rho (Plackett's identity; Drezner and
    Wesolowsky 1990), by 24-point Gauss-Legendre quadrature."""
    th = np.arcsin(np.clip(rho, -0.999999, 0.999999))
    t = 0.5 * th * (_GL_X + 1)
    f = np.exp(-(h * h - 2 * h * k * np.sin(t) + k * k) / (2 * np.cos(t) ** 2))
    return stats.norm.cdf(h) * stats.norm.cdf(k) + 0.5 * th * np.sum(_GL_W * f) / (2 * np.pi)


def fit_transition(bench, con, dry=True, log=print, days=None, state=None):
    """The periodic lag-one transition on con's same-day structure: each day's G_d by least squares on the record's
    analysis-scale lag-1 matrix through the Hermite map of the two days' maps, started from the previous day's; with
    zero flow also the dry-to-dry persistence of each series with zero flow (dry=True). days: only these days (a
    test or a year fitted in parts); state: a dict carrying the previous day's G between parts ("G") and the transition
    so far ("A"). Returns (A, each day's largest misfit on the days fitted)."""
    assert not np.any(np.asarray(con.w0) > 0)
    m = len(con.names)
    T1 = record_lag1(bench, con)
    M0 = con.fit.corr()[:, :m, :m]
    c, sd = coefficients(con)
    K = np.arange(1, c.shape[2] + 1)
    sq = np.array([linalg.sqrtm(M0[d]).real for d in range(365)])
    isq = np.array([np.linalg.inv(x) for x in sq])
    D1 = None
    if con.kind != "gaussian" and dry:
        D1, zcols = record_dry_lag1(bench, con)
        cz = {n: stats.norm.ppf(np.clip(np.asarray(con.pzero[n]), 1e-12, 1 - 1e-12)) for n in con.names}
    A = np.zeros((365, m, m)) if state is None or "A" not in state else state["A"]
    G = np.zeros((m, m)) if state is None or "G" not in state else state["G"]
    worst = []
    t0 = time.time()
    for d in (range(365) if days is None else days):
        dp = (d - 1) % 365
        coef = np.einsum("ik,jk->ijk", c[:, d], c[:, dp]) / np.outer(sd[:, d], sd[:, dp])[..., None]
        dz = [i for i in (zcols if D1 is not None else []) if np.isfinite(D1[d, i])]

        def res(x):
            S1 = sq[d] @ contraction(x.reshape(m, m)) @ sq[dp]          # the scores' lag-1 matrix A_d M0(d-1)
            e = (np.einsum("ijk,ijk->ij", coef, np.clip(S1, -0.999999, 0.999999)[..., None] ** K) - T1[d]).ravel()
            if not dz:
                return e
            extra = []
            for i in dz:
                n = con.names[i]
                pp, pd_ = con.pzero[n][dp], con.pzero[n][d]
                joint = bvn_lower(cz[n][dp], cz[n][d], S1[i, i])
                extra.append((joint - pp * pd_) / np.sqrt(pp * (1 - pp) * pd_ * (1 - pd_)) - D1[d, i])
            return np.r_[e, extra]
        # with the zero-state targets the best fit can lie on the compatibility bound, reached only as G grows
        # without limit: stop when a step lowers the cost by less than 1e-6 of itself
        o = optimize.least_squares(res, G.ravel(), method="trf", xtol=1e-10, ftol=1e-6 if dz else 1e-10)
        G = o.x.reshape(m, m)
        A[d] = sq[d] @ contraction(G) @ isq[dp]
        worst.append(float(np.abs(o.fun).max()))
    if state is not None:
        state["G"], state["A"] = G, A
    log(f"{con.g}: transition fitted in {time.time() - t0:.0f} s; analysis-scale lag-1 misfit, each day's largest: "
        f"median {np.median(worst):.3f}, largest {max(worst):.3f}")
    return A, np.array(worst)


# --------------------------------------------------------------------------------------------------------- nulls
def corr_ds(x, y, day):
    """Correlation pooled over days after each calendar day's mean is removed."""
    mx = np.bincount(day, x, CN.N_DAYS) / np.bincount(day, minlength=CN.N_DAYS)
    my = np.bincount(day, y, CN.N_DAYS) / np.bincount(day, minlength=CN.N_DAYS)
    a, b = x - mx[day], y - my[day]
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def gamma_noise(Y, rng):
    """G.5.3's multiplicative noise: gamma with mean one and shape 1.5 + 6.5 / (1 + Y / median positive Y)."""
    ytil = np.median(Y[Y > 0])
    k = 1.5 + 6.5 / (1 + Y / ytil)
    return rng.gamma(k, 1.0 / k)


def size(target, achieved, lo=0.0, hi=20.0):
    """The noise size at which achieved(sigma), decreasing in sigma, equals target (bisection)."""
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if achieved(mid) > target else (lo, mid)
    return 0.5 * (lo + hi)


def calibrate_nulls(con, per_day=200, seed=1):
    """R1 copies the member most correlated with the observations (a rule fixed in advance); R2 averages all members
    (as their series show them). Each noise is sized so the null's analysis-scale correlation with what it copies
    (each calendar day's mean removed, one-time draws) equals that of G.5.3's multiplicative gamma noise."""
    keep = con.nulls
    con.nulls = None
    C = con.day_corr()
    names = con.names
    r1 = names[1 + int(np.argmax(C[:, 0, 1:].mean(0)))]
    r2 = list(names[1:])
    rng = np.random.default_rng(seed)
    day = np.repeat(np.arange(CN.N_DAYS), per_day)
    Zall, wet = CN._scores(con, day, rng, record=False)
    Q = con.flows(day, Zall, wet)
    e1, e2 = rng.standard_normal(day.size), rng.standard_normal(day.size)
    i1 = names.index(r1)
    Y1 = Q[:, i1]
    t1 = corr_ds(np.sqrt(Y1), np.sqrt(Y1 * gamma_noise(Y1, rng)), day)

    def a1(sig):
        z = (Zall[:, i1] + sig * e1) / np.sqrt(1 + sig ** 2)
        return corr_ds(np.sqrt(Y1), con.values(r1, stats.norm.cdf(z), stats.norm.sf(z), day), day)
    s1 = size(t1, a1)
    con.nulls = dict(r1_member=r1, r2_members=r2, sigma_r1=s1, sigma_r2=0.0)
    idx = [names.index(n) for n in r2]
    Y2 = Q[:, idx].mean(1)
    t2 = corr_ds(np.sqrt(Y2), np.sqrt(Y2 * gamma_noise(Y2, rng)), day)
    wz = np.einsum("nj,nj->n", con.r2_weights()[day], con.shown_scores(day, Zall, wet))

    def a2(sig):
        z = (wz + sig * e2) / np.sqrt(1 + sig ** 2)
        return corr_ds(np.sqrt(Y2), con.values("QObs", stats.norm.cdf(z), stats.norm.sf(z), day), day)
    s2 = size(t2, a2)
    con.nulls = keep
    return dict(r1=r1, r2=r2, s1=s1, s2=s2, t1=t1, t2=t2)


# ------------------------------------------------------------------------------------------------------ day maps
def check_day_maps(bench, con):
    """The day maps rebuilt from the benchmark decade: for each model, the largest differences from the committed
    seasonal mean and spread (fitted to the decade) and window values (wet days); for the observations, the window
    values only (their season comes from the full USGS record: check_observations). Values per series:
    (mean, spread, windows), NaN where not rebuilt here."""
    from validation.synthetic.season_spline import season
    df = read_record(bench, con.g, con.names)
    day = CN.calendar_day(df.index)
    wy = df.index.year.to_numpy() + (df.index.month.to_numpy() >= 10)
    out = {}
    for n in con.names:
        y = np.sqrt(np.clip(df[n].to_numpy(float), 0, None))
        w = y > 0
        dm = ds = np.nan
        if n != "QObs":
            mean, var = season(y[w], day[w], wy[w])
            dm, ds = float(np.abs(np.asarray(mean) - con.m[n]).max()), float(np.abs(np.sqrt(var) - con.s[n]).max())
        dw = 0.0
        for d in range(365):
            k = _window(day, d) & w
            u = np.sort((y[k] - con.m[n][day[k]]) / con.s[n][day[k]])
            sh = np.sort(con.shape[n][d])
            dw = max(dw, np.inf if len(u) != len(sh) else float(np.abs(u - sh).max()))
        out[n] = (dm, ds, dw)
    return out


def _fit_logit(n, z, lam, B, P, iters=50):
    """Penalized cyclic logistic regression: z[d] zeros among n[d] days on calendar day d. Returns the logit."""
    A0 = np.trace(B.T @ (n[:, None] * B)) / np.trace(P)
    g = np.zeros(B.shape[1])
    for _ in range(iters):
        eta = B @ g
        p = 1 / (1 + np.exp(-eta))
        w = n * p * (1 - p) + 1e-9
        zz = eta + (z - n * p) / w
        g_new = np.linalg.solve(B.T @ (w[:, None] * B) + lam * A0 * P / 4, B.T @ (w * zz))
        if np.max(np.abs(g_new - g)) < 1e-8:
            g = g_new
            break
        g = g_new
    return B @ g


def zero_share(zero, day, wy):
    """Zero share by calendar day: a cyclic P-spline in the logit (the season's basis), smoothing by leaving out one
    water year at a time (binomial deviance). zero: 1 on a zero day, 0 on a day with flow, NaN where missing."""
    from validation.synthetic.season_spline import J, LAM, cyclic_basis, cyclic_penalty
    B, P = cyclic_basis(J), cyclic_penalty(J)
    ok = np.isfinite(zero)
    years = np.unique(wy[ok])
    n = np.zeros((years.size, CN.N_DAYS))
    z = np.zeros_like(n)
    for i, w in enumerate(years):
        m = ok & (wy == w)
        np.add.at(n[i], day[m], 1)
        np.add.at(z[i], day[m], zero[m])
    N, Zs = n.sum(0), z.sum(0)
    if Zs.sum() == 0:
        return np.zeros(CN.N_DAYS)
    scores = []
    for lam in LAM:
        dev = 0.0
        for i in range(years.size):
            p = np.clip(1 / (1 + np.exp(-_fit_logit(N - n[i], Zs - z[i], lam, B, P))), 1e-9, 1 - 1e-9)
            dev -= 2 * np.sum(z[i] * np.log(p) + (n[i] - z[i]) * np.log(1 - p))
        scores.append(dev)
    return 1 / (1 + np.exp(-_fit_logit(N, Zs, LAM[int(np.argmin(scores))], B, P)))


def check_observations(usgs, con):
    """The observations' season (mean and spread on days with flow) and zero share rebuilt from the full USGS record
    (CAMELS basin_timeseries_v1p2_metForcing_obsFlow, zip or folder: the basin's forcing file for its area and its
    streamflow file), as the construction's were fitted. Returns the largest differences from the committed values
    (mean, spread, zero share) and the record's water years."""
    from validation.signatures import find, read_camels_flow
    from validation.synthetic.season_spline import season
    src = find(usgs, f"{con.g}_lump_cida_forcing_leap.txt")
    raw = src.read().decode() if hasattr(src, "read") else open(src).read()
    area = float(raw.splitlines()[2]) / 1e6                      # m2 in the file; km2 for read_camels_flow
    q, dates = read_camels_flow(find(usgs, f"{con.g}_streamflow_qc.txt"), area)
    day = CN.calendar_day(dates)
    wy = dates.year.to_numpy() + (dates.month.to_numpy() >= 10)
    y = np.sqrt(np.where(q >= 0, q, np.nan))
    pos = np.isfinite(y) & (y > 0)
    mean, var = season(y[pos], day[pos], wy[pos])
    intermittent = float(np.nanmean(q <= 0)) > 0.01               # as the constructions were built
    p0 = zero_share(np.where(np.isfinite(y), (y <= 0).astype(float), np.nan), day, wy) if intermittent \
        else np.zeros(CN.N_DAYS)
    return (float(np.abs(np.asarray(mean) - con.m["QObs"]).max()), float(np.abs(np.sqrt(var) - con.s["QObs"]).max()),
            float(np.abs(p0 - con.pzero["QObs"]).max()), int(np.unique(wy[np.isfinite(y)]).size))


# --------------------------------------------------------------------------------------------------------- check
def check(bench, g, steps, log=print, usgs=None):
    from validation.fully_synthetic.fingerprint import file_sha256
    con = CN.Construction(g)
    for r in con.stale():
        log(r)
    sha, rec = file_sha256(os.path.join(bench, f"{g}_benchmark_models.nc")), con.meta.get("bench_sha256")
    log(f"{g} benchmark file: " + ("the file the construction was fitted to" if sha == rec else
        f"DIFFERS from the file the construction was fitted to (SHA-256 {sha[:16]}..., recorded {str(rec)[:16]}...): "
        "every comparison below is against other data"))
    meta_floor = float(json.loads(str(np.load(os.path.join(CN.DATA, f"{g}.npz"))["meta"]))["own_variance_floor"])
    m = len(con.names)
    if "maps" in steps:
        for n, (dm, ds, dw) in check_day_maps(bench, con).items():
            log(f"{g} maps {n}: seasonal mean {dm:.1e}, spread {ds:.1e}, window values {dw:.1e}"
                + (" (the season from the full USGS record: see the observations' line)" if n == "QObs" else ""))
        if usgs:
            dm, ds, dp, ny = check_observations(usgs, con)
            log(f"{g} observations from the USGS record ({ny} water years): seasonal mean {dm:.1e}, spread {ds:.1e}, "
                f"zero share {dp:.1e}")
        else:
            log(f"{g} observations: season and zero share NOT CHECKED (give --usgs, the CAMELS "
                "basin_timeseries_v1p2_metForcing_obsFlow zip or folder)")
    if "floor" in steps:
        f, where, beyond = floor_rule(bench, con)
        log(f"{g} floor rule: {f:.5f} (largest representable target {1 - f:.5f}, {where}; {beyond} member-pair-days "
            f"beyond reach); committed floor {meta_floor}")
    if "sameday" in steps:
        new = (fit_sameday(bench, con, meta_floor, log) if con.kind == "gaussian"
               else fit_sameday_censored(bench, con, meta_floor, log=log))
        d = np.abs(new.fit.corr()[:, :m, :m] - con.fit.corr()[:, :m, :m])
        log(f"{g} same-day refit from the committed structure: score correlations move by at most {d.max():.4f} "
            f"(mean {d.mean():.5f})")
    if "transition" in steps:
        A, _ = fit_transition(bench, con, log=log)
        log(f"{g} transition refit on the committed structure: largest change of A {np.abs(A - con.transition).max():.2e}")
    if "nulls" in steps:
        r = calibrate_nulls(con)
        log(f"{g} nulls: R1 copies {r['r1']} (committed {con.nulls['r1_member']}), sigma {r['s1']:.4f} (committed "
            f"{con.nulls['sigma_r1']:.4f}); R2 sigma {r['s2']:.4f} (committed {con.nulls['sigma_r2']:.4f})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check")
    p.add_argument("--bench", required=True, help="the folder of the benchmark files <gauge>_benchmark_models.nc")
    p.add_argument("--basins", nargs="+", default=CN.BASINS)
    p.add_argument("--usgs", default=None, help="the CAMELS basin_timeseries_v1p2_metForcing_obsFlow zip or folder: "
                   "also rebuild the observations' season and zero share from the full USGS record")
    p.add_argument("--steps", nargs="+", default=["maps", "floor", "sameday", "transition", "nulls"],
                   choices=["maps", "floor", "sameday", "transition", "nulls"])
    a = ap.parse_args(argv)
    for g in a.basins:
        check(a.bench, g, a.steps, log=lambda s: print(s, flush=True), usgs=a.usgs)


if __name__ == "__main__":
    main()

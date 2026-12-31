"""Known answers for the group A ensemble, uncensored, perennial basins.

Definitions (Appendix G as amended by the workplan; nothing from the method's procedure):
  free-form   f = I(O; C | Z, day) in nats: the conditional mutual information of the construction's flows. Mutual
              information does not change under a monotone transform of each series, so on each day it is the
              Gaussian value of the day's scores, 0.5 log[(1 - R2_O|Z) / (1 - R2_O|Z,C)]; the answer is its mean
              over the 365 calendar days.
  linear      rho2 = (sum_d E[r_O r_C])^2 / (sum_d E[r_O^2] sum_d E[r_C^2]), r = y - E[y | Z, day] on the analysis
              scale y = sqrt(flow): the squared correlation of the residuals from the TRUE conditional means
              (informational; zero whenever C adds nothing given Z).
  nonlinear   eta = 1 - sum_d E[Var(y_O | Z, C, day)] / sum_d E[Var(y_O | Z, day)].
Given the selected formulations' scores z_Z, the scores (Z_O, Z_C) are bivariate normal with mean B z_Z and a fixed
covariance; the mean (mu_O, mu_C) is bivariate normal over z_Z. Each day's expectations are therefore Gauss-Hermite
integrals: inner over (Z_O, Z_C) given the mean, outer over the mean, through the day's maps y = h_d(z).
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def gh(n):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w / w.sum()


def r2(C, Z, target=0):
    if not Z:
        return 0.0
    s = C[target, Z]
    return float(s @ np.linalg.solve(C[np.ix_(Z, Z)], s))


DAY_WEIGHT = np.ones(365)
DAY_WEIGHT[58] = 1.25                  # 29 February shares 28 February's calendar day (calendar_day), so the record
DAY_WEIGHT /= DAY_WEIGHT.mean()        # holds that day 1.25 times as often: the answers pool the days as the tests do


def free_form(Cd, o, c, Z):
    """Mean over days (DAY_WEIGHT) of the Gaussian CMI. Cd: (365, p, p) daily correlation matrices; o, c, Z: indices."""
    v = [0.5 * np.log((1 - r2(C, list(Z), o)) / (1 - r2(C, list(Z) + [c], o))) for C in Cd]
    return float(np.average(v, weights=DAY_WEIGHT[:len(Cd)]))


def _cond(C, o, c, Z):
    """Given z_Z: (Z_o, Z_c) mean = B z_Z, covariance S (2x2); mean's covariance M = B C_ZZ B' (2x2)."""
    idx = [o, c]
    if Z:
        Czz = C[np.ix_(Z, Z)]
        Coz = C[np.ix_(idx, Z)]
        B = np.linalg.solve(Czz, Coz.T).T
        M = B @ Czz @ B.T
    else:
        M = np.zeros((2, 2))
    S = C[np.ix_(idx, idx)] - M
    return S, M


def _chol2(A):
    A = 0.5 * (A + A.T)
    w, v = np.linalg.eigh(A)
    return v * np.sqrt(np.maximum(w, 0.0))


def day_moments(C, ho, hc, o, c, Z, n_in=20, n_out=16):
    """E[r_O r_C], E[r_O^2], E[r_C^2], E[Var(y_O | Z, C)] for one day. ho, hc: maps from score to y."""
    S, M = _cond(C, o, c, Z)
    x_in, w_in = gh(n_in)
    x_out, w_out = gh(n_out)
    Ls, Lm = _chol2(S), _chol2(M)
    # outer nodes for the mean, inner nodes for the deviation
    U1, U2 = np.meshgrid(x_out, x_out, indexing="ij"); Wout = np.outer(w_out, w_out).ravel()
    mu = (Lm @ np.vstack([U1.ravel(), U2.ravel()])).T                       # (No, 2)
    V1, V2 = np.meshgrid(x_in, x_in, indexing="ij"); Win = np.outer(w_in, w_in).ravel()
    dev = (Ls @ np.vstack([V1.ravel(), V2.ravel()])).T                      # (Ni, 2)
    zo = mu[:, None, 0] + dev[None, :, 0]
    zc = mu[:, None, 1] + dev[None, :, 1]
    yo, yc = ho(zo.ravel()).reshape(zo.shape), hc(zc.ravel()).reshape(zc.shape)
    Eo = yo @ Win; Ec = yc @ Win                                            # E[y | Z] at each outer node
    cov = (yo * yc) @ Win - Eo * Ec
    vo = (yo * yo) @ Win - Eo ** 2
    vc = (yc * yc) @ Win - Ec ** 2
    E_rr, E_oo, E_cc = Wout @ cov, Wout @ vo, Wout @ vc
    # E[Var(y_O | Z, C)]: given z_Z and z_C, Z_O ~ N(mu', s'^2); mu' over (z_Z, z_C) is 1-D normal
    idx = list(Z) + [c]
    s = C[o, idx]
    b = np.linalg.solve(C[np.ix_(idx, idx)], s)
    vproj = float(s @ b)
    sres = np.sqrt(max(1 - vproj, 0.0))
    m1 = np.sqrt(max(vproj, 0.0)) * x_out[:, None] + sres * x_in[None, :]
    y1 = ho(m1.ravel()).reshape(m1.shape)
    Ev = w_out @ ((y1 * y1) @ w_in - (y1 @ w_in) ** 2)
    return E_rr, E_oo, E_cc, Ev


def linear_nonlinear(Cd, maps, o, c, Z, days=None, **kw):
    """Linear (informational) and nonlinear answers, pooled over days. maps[i](d) -> score-to-y function."""
    days = range(len(Cd)) if days is None else days
    t = np.zeros(4)
    for d in days:
        t += DAY_WEIGHT[d] * np.array(day_moments(Cd[d], maps[o](d), maps[c](d), o, c, list(Z), **kw))
    rho2 = t[0] ** 2 / (t[1] * t[2])
    eta = 1 - t[3] / t[1]
    return rho2, eta


# ----------------------------------------------------------------------------------------------------------------
# Exact piecewise integration (the maps are piecewise linear in probability, kinked at each plotting position)
# ----------------------------------------------------------------------------------------------------------------
_GLX, _GLW = np.polynomial.legendre.leggauss(4)


def _nodes(edges, width):
    """4-point Gauss-Legendre nodes on the pieces between sorted edges, each split to at most `width`."""
    a0, b0 = edges[:-1], edges[1:]
    k = np.maximum(1, np.ceil((b0 - a0) / width).astype(int))
    a = np.concatenate([a0[i] + (b0[i] - a0[i]) * np.arange(k[i]) / k[i] for i in range(a0.size)])
    b = np.concatenate([a0[i] + (b0[i] - a0[i]) * np.arange(1, k[i] + 1) / k[i] for i in range(a0.size)])
    return ((0.5 * (b - a)[:, None] * _GLX[None, :] + 0.5 * (a + b)[:, None]).ravel(),
            (0.5 * (b - a)[:, None] * _GLW[None, :]).ravel())


Z_END = 10.0          # beyond +-10 the normal probability is below 1e-23: the map is taken as constant there


class Map1:
    """One series on one day as a function of its normal score: y = DayMap.value_z(z) (flowmap.DayMap, strictly
    increasing), censored at tau if given. Nodes for exact integration against smooth weights: the body between its
    kinks (the plotting positions; pieces at most 0.05 wide), the smooth low end below p+ and the exponential top
    end (pieces at most 0.1 wide), 4 Gauss-Legendre points each, over [-10, 10]."""

    def __init__(self, dm, tau=None):
        zk = stats.norm.ppf(dm.kinks_p())
        edges = [np.array([-Z_END]), zk, np.array([Z_END])]
        self.ztau = None
        if tau is not None:
            ptau = float(dm.prob(np.array([tau]))[0])
            self.ztau = float(stats.norm.ppf(np.clip(ptau, 1e-300, 1 - 1e-16)))
            edges.append(np.array([self.ztau]))
        e = np.unique(np.clip(np.concatenate(edges), -Z_END, Z_END))
        z1, w1 = _nodes(e[(e <= zk[0])], 0.1) if (e <= zk[0]).sum() > 1 else (np.zeros(0), np.zeros(0))
        z2, w2 = _nodes(e[(e >= zk[0]) & (e <= zk[-1])], 0.05)
        z3, w3 = _nodes(e[(e >= zk[-1])], 0.1) if (e >= zk[-1]).sum() > 1 else (np.zeros(0), np.zeros(0))
        self.z, self.w = np.r_[z1, z2, z3], np.r_[w1, w2, w3]
        y = dm.value_z(self.z)
        self.y = y if tau is None else np.maximum(y, tau)
        self.phi = stats.norm.pdf(self.z)
        self.zlo, self.zhi = -Z_END, Z_END
        yl, yh = dm.value_z(np.array([-Z_END, Z_END]))
        self.ylo, self.yhi = (yl, yh) if tau is None else (max(yl, tau), max(yh, tau))

    def moment(self, k):
        inner = float(np.sum(self.w * self.phi * self.y ** k))
        return inner + self.ylo ** k * stats.norm.cdf(self.zlo) + self.yhi ** k * stats.norm.sf(self.zhi)

    def G(self, mu, sig):
        """E[y(mu + sig V)], V ~ N(0, 1), for an array mu."""
        mu = np.atleast_1d(np.asarray(mu, float))
        if sig < 1e-9:
            return np.interp(mu, np.r_[self.zlo, self.z, self.zhi], np.r_[self.ylo, self.y, self.yhi])
        k = stats.norm.pdf((self.z[None, :] - mu[:, None]) / sig) / sig
        return (k @ (self.w * self.y) + self.ylo * stats.norm.cdf((self.zlo - mu) / sig)
                + self.yhi * stats.norm.sf((self.zhi - mu) / sig))

    def Eprod(self, other, rho):
        """E[y_self(Z1) y_other(Z2)] for standard bivariate normal (Z1, Z2) with correlation rho."""
        sg = np.sqrt(max(1 - rho ** 2, 0.0))
        inner = float(np.sum(self.w * self.phi * self.y * other.G(rho * self.z, sg)))
        # self's constant tails: E[y_other(Z2) ; Z1 < zlo] and ; Z1 > zhi, by Gauss-Legendre over the tail in Z1
        t = 0.0
        for lo, hi, yc in ((-9.0, self.zlo, self.ylo), (self.zhi, 9.0, self.yhi)):
            if hi <= lo:
                continue
            x = 0.5 * (hi - lo) * _OLX + 0.5 * (hi + lo); ww = 0.5 * (hi - lo) * _OLW
            t += yc * float(np.sum(ww * stats.norm.pdf(x) * other.G(rho * x, sg)))
        return inner + t


def day_moments_exact(C, mo, mc, o, c, Z, n_out=20):
    """E[r_O r_C], E[r_O^2], E[r_C^2], E[Var(y_O | Z, C)] for one day; mo, mc: Map1 of O and C."""
    S, M = _cond(C, o, c, Z)
    rho = C[o, c]
    Eyy = float(np.sum(mo.w * mo.phi * mo.y * mc.G(rho * mo.z, np.sqrt(max(1 - rho ** 2, 0.0)))))
    Eoo, Ecc = mo.moment(2), mc.moment(2)
    so, sc = np.sqrt(max(S[0, 0], 0.0)), np.sqrt(max(S[1, 1], 0.0))
    x, w = gh(n_out)
    if np.trace(M) > 1e-12:
        L = _chol2(M)
        U1, U2 = np.meshgrid(x, x, indexing="ij"); W = np.outer(w, w).ravel()
        mu = (L @ np.vstack([U1.ravel(), U2.ravel()])).T
        Go, Gc = mo.G(mu[:, 0], so), mc.G(mu[:, 1], sc)
        EGG, EGo2, EGc2 = W @ (Go * Gc), W @ Go ** 2, W @ Gc ** 2
    else:
        go, gc = mo.moment(1), mc.moment(1)
        EGG, EGo2, EGc2 = go * gc, go ** 2, gc ** 2
    idx = list(Z) + [c]
    s = C[o, idx]
    vp = float(s @ np.linalg.solve(C[np.ix_(idx, idx)], s))
    G1 = mo.G(np.sqrt(max(vp, 0.0)) * x, np.sqrt(max(1 - vp, 0.0)))
    EG1 = w @ G1 ** 2
    return Eyy - EGG, Eoo - EGo2, Ecc - EGc2, Eoo - EG1


def linear_nonlinear_exact(Cd, maps1, o, c, Z, days=None, n_out=20):
    """maps1[i][d]: Map1 of series i on day d."""
    days = range(len(Cd)) if days is None else days
    t = np.zeros(4)
    for d in days:
        t += DAY_WEIGHT[d] * np.array(day_moments_exact(Cd[d], maps1[o][d], maps1[c][d], o, c, list(Z), n_out))
    return t[0] ** 2 / (t[1] * t[2]), 1 - t[3] / t[1]


def construction_maps1(con, days=range(365)):
    return [{d: Map1(con.daymap(n, d)) for d in days} for n in con.series]


_OLX, _OLW = np.polynomial.legendre.leggauss(240)


def set_outer_nodes(n):
    """The outer Gauss-Legendre rule's size (240 by default; doubled to refine an answer near a floor)."""
    global _OLX, _OLW
    _OLX, _OLW = np.polynomial.legendre.leggauss(n)


def _outer_nodes(v):
    """Nodes and weights for E[f(mu)], mu ~ N(0, v), on a dense Gauss-Legendre grid over +-8 standard deviations."""
    u = 8.0 * _OLX
    w = 8.0 * _OLW * stats.norm.pdf(u)
    return np.sqrt(max(v, 0.0)) * u, w / w.sum()


def day_moments_exact2(C, mo, mc, o, c, Z):
    S, M = _cond(C, o, c, Z)
    Eyy = mo.Eprod(mc, C[o, c])
    Eoo, Ecc = mo.moment(2), mc.moment(2)
    so, sc = np.sqrt(max(S[0, 0], 0.0)), np.sqrt(max(S[1, 1], 0.0))
    vo = M[0, 0]
    if vo > 1e-12:
        mu, w = _outer_nodes(vo)
        beta = M[0, 1] / vo
        tau2 = max(M[1, 1] - M[0, 1] ** 2 / vo, 0.0)
        Go = mo.G(mu, so)
        Gc_cond = mc.G(beta * mu, np.sqrt(sc ** 2 + tau2))           # E[G_c(mu_c) | mu_o]: a normal convolution
        EGG, EGo2 = w @ (Go * Gc_cond), w @ Go ** 2
        muc, wc = _outer_nodes(M[1, 1])
        EGc2 = wc @ mc.G(muc, sc) ** 2
    else:
        go = mo.moment(1)
        EGG = go * mc.G(np.array([0.0]), np.sqrt(sc ** 2 + M[1, 1]))[0] if M[1, 1] > 1e-12 else go * mc.moment(1)
        EGo2 = go ** 2
        if M[1, 1] > 1e-12:
            muc, wc = _outer_nodes(M[1, 1]); EGc2 = wc @ mc.G(muc, sc) ** 2
        else:
            EGc2 = mc.moment(1) ** 2
    idx = list(Z) + [c]
    s = C[o, idx]
    vp = float(s @ np.linalg.solve(C[np.ix_(idx, idx)], s))
    mu1, w1 = _outer_nodes(vp)
    EG1 = w1 @ mo.G(mu1, np.sqrt(max(1 - vp, 0.0))) ** 2
    return Eyy - EGG, Eoo - EGo2, Ecc - EGc2, Eoo - EG1


def linear_nonlinear_exact2(Cd, maps1, o, c, Z, days=None):
    days = range(len(Cd)) if days is None else days
    t = np.zeros(4)
    for d in days:
        t += DAY_WEIGHT[d] * np.array(day_moments_exact2(Cd[d], maps1[o][d], maps1[c][d], o, c, list(Z)))
    return t[0] ** 2 / (t[1] * t[2]), 1 - t[3] / t[1]


# ----------------------------------------------------------------------------------------------------------------
# Censoring at the 0.9 quantile of each series' distribution over the year (O and the candidate only)
# ----------------------------------------------------------------------------------------------------------------
def day_cdf(con, n, d, y):
    """P(y_n <= y) on day d (the inverse of the day map)."""
    return con.daymap(n, d).prob(np.atleast_1d(np.asarray(y, float)))


def year_threshold(con, n, quantile=0.9, days=range(365)):
    """The series' quantile over the year: F_year(tau) = mean over days (DAY_WEIGHT) of F_d(tau) = quantile
    (bisection)."""
    lo = 0.0
    hi = max(con.daymap(n, d).value(np.array([0.999999]))[0] for d in days)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        F = np.average([day_cdf(con, n, d, mid)[0] for d in days], weights=DAY_WEIGHT[list(days)])
        lo, hi = (mid, hi) if F < quantile else (lo, mid)
    return 0.5 * (lo + hi)


def Map1c(dm, tau):
    """Map1 of the censored series y* = max(y, tau); its threshold score ztau is a piece boundary."""
    return Map1(dm, tau)


def censored_maps(con, quantile=0.9, days=range(365)):
    """Per series: (tau, {day: Map1c}, {day: score threshold c(d)})."""
    out = []
    for n in con.series:
        tau = year_threshold(con, n, quantile)
        mp = {d: Map1c(con.daymap(n, d), tau) for d in days}
        out.append((tau, mp, {d: mp[d].ztau for d in days}))
    return out


def nonlinear_censored_day(C, mo, mc, cC, o, c, Z, n_mu=64, n_z=96, n_grid=1801, cubic=True):
    """E[Var(O* | Z)] and E[Var(O* | Z, C*)] for one day; mo: Map1c of O; C* censored below the score cC.
    Given z_Z: (Z_O, Z_C) ~ N(mu, S), mu ~ N(0, M). On C* above its threshold z_C is known; at it, only
    Z_C < cC is known."""
    S, M = _cond(C, o, c, Z)
    Eoo = mo.moment(2)
    so = np.sqrt(max(S[0, 0], 0.0))
    if M[0, 0] > 1e-12:
        mu1, w1 = _outer_nodes(M[0, 0]); EG = w1 @ mo.G(mu1, so) ** 2
    else:
        EG = mo.moment(1) ** 2
    t1 = Eoo - EG
    sc = np.sqrt(max(S[1, 1], 0.0))
    kap = S[0, 1] / S[1, 1]
    soc = np.sqrt(max(S[0, 0] - S[0, 1] ** 2 / S[1, 1], 0.0))
    # G_O(m; soc) tabulated on a fine grid of m (smooth in m for soc > 0), by a cubic spline: linear interpolation
    # biased the inner term upward (by 1.9e-4 for an exact null), cubic is exact to 1e-10 there
    mg = np.linspace(-9, 9, n_grid)
    Gt = mo.G(mg, soc)
    if cubic:
        from scipy.interpolate import CubicSpline
        _cs = CubicSpline(mg, Gt)
        g = lambda m_: _cs(np.clip(m_, -9, 9))
    else:
        g = lambda m_: np.interp(m_, mg, Gt)
    # outer nodes for mu (2-D): principal axes of M on dense Gauss-Legendre grids
    ev, evec = np.linalg.eigh(0.5 * (M + M.T)); ev = np.maximum(ev, 0.0)
    x, w = np.polynomial.legendre.leggauss(n_mu); x, w = 8 * x, 8 * w * stats.norm.pdf(8 * x)
    w = w / w.sum()
    U1, U2 = np.meshgrid(x, x, indexing="ij"); W = np.outer(w, w).ravel()
    mu = (np.sqrt(ev[0]) * U1.ravel())[:, None] * evec[:, 0][None, :] + (np.sqrt(ev[1]) * U2.ravel())[:, None] * evec[:, 1][None, :]
    # inner over z_C: above cC on nodes gathered from the threshold upward; below by Gauss-Legendre in probability
    bstd = (cC - mu[:, 1]) / sc                                     # standardized threshold per outer node
    xz, wz = np.polynomial.legendre.leggauss(n_z)
    u = 0.5 * (xz + 1); wu = 0.5 * wz
    Pa = stats.norm.sf(bstd)[:, None]
    pa = Pa * (1 - (1 - u[None, :]) ** 3); dpa = Pa * 3 * (1 - u[None, :]) ** 2 * wu[None, :]
    za = stats.norm.isf(np.clip(Pa - pa, 1e-300, 1)); za = np.where(np.isfinite(za), za, bstd[:, None])
    above = (dpa * g(mu[:, :1] + kap * sc * za) ** 2).sum(1)
    Pb = stats.norm.cdf(bstd)[:, None]
    zb = stats.norm.ppf(np.clip(Pb * u[None, :], 1e-300, 1))
    Eb = (Pb * wu[None, :] * g(mu[:, :1] + kap * sc * zb)).sum(1) / np.maximum(Pb[:, 0], 1e-300)
    below = Pb[:, 0] * Eb ** 2
    t2 = Eoo - W @ (above + below)
    return t1, t2


def linear_censored_day(C, mo, mc, o, c, Z):
    """E[r*_O r*_C], E[r*_O^2], E[r*_C^2] for one day with the censored maps (Z uncensored and Gaussian)."""
    return day_moments_exact2(C, mo, mc, o, c, Z)[:3]

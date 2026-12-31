"""Censored free-form answer: I(O*; C* | Z) for one day, Gaussian scores censored at the given score thresholds."""
"""One censored candidate C, censored observations O, uncensored Z: deterministic known answers.
Given Z, (Z_O, Z_C) is bivariate normal with mean B z_Z and fixed covariance. Prototype, not in the repository."""
import numpy as np
from scipy import stats
from numpy.polynomial.legendre import leggauss

def conditional(R, Z, C):
    """B (2 x |Z|), conditional sds (s_O, s_C), conditional correlation rho, and the covariance of the mean."""
    T = [0, C]
    if Z:
        Szz = R[np.ix_(Z, Z)]; Stz = R[np.ix_(T, Z)]
        B = np.linalg.solve(Szz, Stz.T).T
        V = R[np.ix_(T, T)] - B @ Stz.T
        M = B @ Szz @ B.T
    else:
        B = np.zeros((2, 0)); V = R[np.ix_(T, T)]; M = np.zeros((2, 2))
    s = np.sqrt(np.diag(V)); rho = V[0, 1] / (s[0] * s[1])
    return B, s, rho, M

def _gl(lo, hi, n):
    x, w = leggauss(n)
    return 0.5 * (hi - lo) * x + 0.5 * (hi + lo), 0.5 * (hi - lo) * w

def mi_censored_bvn(a, b, rho, n=64):
    """I(X*; Y*) in nats for standard bivariate normal (X, Y) with correlation rho, each censored below its
    threshold (a for X, b for Y, in standardized units). a, b are arrays (same shape)."""
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
    r = np.sqrt(1 - rho * rho)
    Pa, Pb = stats.norm.cdf(a), stats.norm.cdf(b)
    P00 = np.array([stats.multivariate_normal.cdf([ai, bi], cov=[[1, rho], [rho, 1]]) for ai, bi in zip(a, b)]) \
        if a.size < 50 else _bvn_cdf(a, b, rho)
    I = np.where(P00 > 0, P00 * np.log(np.maximum(P00, 1e-300) / np.maximum(Pa * Pb, 1e-300)), 0.0)
    # one censored: integrate over the uncensored one above its threshold (tail-gathered nodes in probability)
    def one(t, c):                                   # uncensored variable above t, the other censored below c
        u, wu = _gl(0.0, 1.0, n)
        p = stats.norm.sf(t)[:, None] * (1 - (1 - u[None, :])**3)        # mass above t, gathered toward t
        dp = stats.norm.sf(t)[:, None] * 3 * (1 - u[None, :])**2 * wu[None, :]
        y = stats.norm.isf(stats.norm.sf(t)[:, None] - p)
        y = np.where(np.isfinite(y), y, t[:, None])
        g = stats.norm.cdf((c[:, None] - rho * y) / r)
        Pc = stats.norm.cdf(c)[:, None]
        return (dp * np.where(g > 0, g * np.log(np.maximum(g, 1e-300) / np.maximum(Pc, 1e-300)), 0.0)).sum(1)
    I += one(b, a) + one(a, b)
    # both uncensored: over y above b, the x above a in closed form with truncated normal moments
    u, wu = _gl(0.0, 1.0, n)
    sb = stats.norm.sf(b)[:, None]
    p = sb * (1 - (1 - u[None, :])**3); dp = sb * 3 * (1 - u[None, :])**2 * wu[None, :]
    y = stats.norm.isf(sb - p); y = np.where(np.isfinite(y), y, b[:, None])
    mu = rho * y; al = (a[:, None] - mu) / r
    P = stats.norm.sf(al); phi = stats.norm.pdf(al)
    E1 = mu * P + r * phi                            # E[x 1{x > a} | y]
    E2 = (mu * mu + r * r) * P + r * (mu + a[:, None]) * phi   # E[x^2 1{x > a} | y]
    # log [phi2 / (phi phi)] = -0.5 log(1 - rho^2) - (rho^2 (x^2 + y^2) - 2 rho x y) / (2 (1 - rho^2))
    L = -0.5 * np.log(1 - rho * rho) * P - (rho * rho * (E2 + y * y * P) - 2 * rho * y * E1) / (2 * r * r)
    I += (dp * L).sum(1)
    return I

def _bvn_cdf(a, b, rho, n=64):
    """P(X < a, Y < b), standard bivariate normal: integrate over y below b."""
    r = np.sqrt(1 - rho * rho)
    u, wu = _gl(0.0, 1.0, n)
    Pb = stats.norm.cdf(b)[:, None]
    y = stats.norm.ppf(np.clip(Pb * u[None, :], 1e-300, 1))
    return (Pb * wu[None, :] * stats.norm.cdf((a[:, None] - rho * y) / r)).sum(1)

def grid1(span=8.0, fine=0.05, core=7.0):
    x = np.r_[np.arange(-span * 8, -core, 0.5), np.arange(-core, core, fine), np.arange(core, span * 8, 0.5)]
    return x

def f_free_form_censored(R, Z, C, cO, cC, n=256, fine=0.05):
    """I(O*; C* | Z) for one censored candidate C, averaged over the normal distribution of Z's conditional mean."""
    B, s, rho, M = conditional(R, Z, C)
    # standardized thresholds a = (cO - mO)/sO, b = (cC - mC)/sC; (a, b) is normal with these moments
    mean = np.array([cO / s[0], cC / s[1]]); Cab = M / np.outer(s, s)
    ev, evec = np.linalg.eigh(Cab); ev = np.maximum(ev, 0)
    keep = ev > 1e-12 * max(ev.max(), 1e-300)
    if not keep.any():
        return float(mi_censored_bvn(mean[:1], mean[1:], rho, n)[0])
    # integrate in the principal axes, on a grid fine in the units of a and b (where the integrand varies)
    axes = [np.sqrt(e) * v for e, v in zip(ev[keep], evec[:, keep].T)]
    pts, wts = [], []
    gr = [np.arange(-8 * np.sqrt(e), 8 * np.sqrt(e) + fine, fine) if np.sqrt(e) * 16 / fine < 4000 else
          np.linspace(-8 * np.sqrt(e), 8 * np.sqrt(e), 4000) for e in ev[keep]]
    if len(gr) == 1:
        t = gr[0]; w = stats.norm.pdf(t / np.sqrt(ev[keep][0])) / np.sqrt(ev[keep][0]) * np.gradient(t)
        ab = mean[None, :] + t[:, None] * evec[:, keep][:, 0][None, :]
    else:
        T1, T2 = np.meshgrid(gr[0], gr[1], indexing="ij")
        w = (stats.norm.pdf(T1 / np.sqrt(ev[keep][0])) / np.sqrt(ev[keep][0]) * np.gradient(gr[0])[:, None] *
             stats.norm.pdf(T2 / np.sqrt(ev[keep][1])) / np.sqrt(ev[keep][1]) * np.gradient(gr[1])[None, :]).ravel()
        ab = mean[None, :] + T1.ravel()[:, None] * evec[:, 0][None, :] + T2.ravel()[:, None] * evec[:, 1][None, :]
        sel = w > 1e-14 * w.max(); ab, w = ab[sel], w[sel]
    out = 0.0
    for i in range(0, len(w), 20000):
        out += float(w[i:i+20000] @ mi_censored_bvn(ab[i:i+20000, 0], ab[i:i+20000, 1], rho, n))
    return out / w.sum()



"""The season of a series on the analysis scale by the smoother approved for the FS season (WORKPLAN, 24 Dec), not
the method's harmonics: a cyclic penalized spline (cyclic cubic B-splines, 52 equally spaced knots, cyclic
second-difference penalty; Eilers and Marx 1996, 2010) for the mean, and the same spline with a log link on the
squared anomalies (penalized gamma regression) for the spread. The amount of smoothing is chosen by leaving out
one water year at a time (whole water years are nearly independent; Altman 1990; Opsomer, Wang and Yang 2001).
The same code as scripts/fs_season_ensemble_fit.py, Part A, which builds the constructions' season."""
from __future__ import annotations

import numpy as np

N_DAYS = 365
J = 52
LAM = np.logspace(-3, 7, 41)


def cyclic_basis(J, days=np.arange(N_DAYS)):
    h = N_DAYS / J
    u = (days[:, None] - h * np.arange(J)[None, :]) / h
    u = (u + J / 2) % J - J / 2
    a = np.abs(u)
    return np.where(a < 1, (2 - a) ** 3 / 6 - 4 * (1 - a) ** 3 / 6, np.where(a < 2, (2 - a) ** 3 / 6, 0.0))


def cyclic_penalty(J):
    D = np.zeros((J, J))
    for i in range(J):
        D[i, i], D[i, (i + 1) % J], D[i, (i + 2) % J] = 1.0, -2.0, 1.0
    return D.T @ D


B, P = cyclic_basis(J), cyclic_penalty(J)


def _aggregates(y, day, wy, power):
    ok = np.isfinite(y)
    years = np.unique(wy[ok])
    out = np.zeros((len(power), years.size, N_DAYS))
    for i, w in enumerate(years):
        m = ok & (wy == w)
        for k, f in enumerate(power):
            np.add.at(out[k, i], day[m], f(y[m]))
    return out


def _fit_mean(n, s, lam):
    return B @ np.linalg.solve(B.T @ (n[:, None] * B) + lam * P, B.T @ s)


def _fit_logvar(n, r2, lam, g=None, iters=100, coef=False):
    """Penalized gamma regression, log link, by Fisher scoring with step halving on the penalized deviance (the
    standard safeguard for IRLS; McCullagh and Nelder, 1989), so that it converges for heavy-tailed series. g:
    starting coefficients (the problem is convex, so the optimum does not depend on the start)."""
    A = B.T @ (n[:, None] * B)
    if g is None:
        mbar = np.where(n > 0, r2 / np.maximum(n, 1), np.nan)
        g = np.linalg.lstsq(B, np.log(np.where(np.isfinite(mbar), mbar, np.nanmean(mbar))), rcond=None)[0]

    def objective(c):
        eta = B @ c
        with np.errstate(over="ignore"):
            v = np.sum(n * eta + r2 * np.exp(-eta)) + 0.5 * lam * c @ P @ c
        return v if np.isfinite(v) else np.inf
    f = objective(g)
    for _ in range(iters):
        eta = B @ g
        with np.errstate(over="ignore"):
            g_new = np.linalg.solve(A + lam * P, B.T @ (n * (eta - 1) + r2 * np.exp(-eta)))
        step = g_new - g
        t, f_new = 1.0, objective(g_new) if np.all(np.isfinite(g_new)) else np.inf
        while f_new > f and t > 1e-8:
            t *= 0.5
            f_new = objective(g + t * step)
        if f_new > f:
            break
        g, f_old, f = g + t * step, f, f_new
        if np.max(np.abs(t * step)) < 1e-8 or f_old - f < 1e-12 * max(1.0, abs(f)):
            break
    return g if coef else B @ g


def season(y, day, wy):
    """(mean, variance) by calendar day, each a cyclic P-spline with its smoothing chosen by leaving out water years."""
    n, s, ss = _aggregates(y, day, wy, (np.ones_like, lambda v: v, lambda v: v * v))
    N, S = n.sum(0), s.sum(0)
    scale = np.trace(B.T @ (N[:, None] * B)) / np.trace(P)
    cv = [sum(np.sum(ss[i] - 2 * m * s[i] + n[i] * m * m) for i in range(n.shape[0])
              for m in [_fit_mean(N - n[i], S - s[i], lam * scale)]) for lam in LAM]
    mean = _fit_mean(N, S, LAM[int(np.argmin(cv))] * scale)
    r = y - mean[day]
    r2, lr2 = _aggregates(r, day, wy, (lambda v: v * v, lambda v: np.log(np.maximum(v * v, 1e-12))))
    R2 = r2.sum(0)
    dev, gs, g = [], [], None
    for lam in LAM:                                   # warm starts along the smoothing path, then for each held-out year
        g = _fit_logvar(N, R2, lam * scale, g, coef=True)
        gs.append(g)
        dev.append(sum(2 * np.sum(r2[i] * np.exp(-e) - (lr2[i] - n[i] * e) - n[i]) for i in range(n.shape[0])
                       for e in [_fit_logvar(N - n[i], R2 - r2[i], lam * scale, g)]))
    return mean, np.exp(B @ gs[int(np.argmin(dev))])


def standardized(a, days, wy):
    """Standardized anomalies of the analysis-scale series a by its own season (fitted on this record)."""
    mean, var = season(np.asarray(a, float), days, wy)
    return (a - mean[days]) / np.sqrt(var[days])

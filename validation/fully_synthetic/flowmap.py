"""Each series' flow on one day as a strictly increasing function of its probability.

Body. y = m(d) + s(d) Q_d(p): Q_d the day's window of deseasonalized values (+-15 days, pooled over years), linear
between the plotting positions (k + 0.5)/n, as the fit's transform ranks them.

Ties (rounded records) collapse to one point at their mean plotting position (the mid-distribution; Parzen 2004,
Statistical Science 19:652), so the body is strictly increasing.

Low end. Where the body would fall to zero or below (the additive seasonal adjustment applied to values from other
days of the window), and below the lowest plotting position, Brunner et al. (2019, HESS 23:3175) replace values by
draws from a uniform distribution between zero and the day's smallest value. Here the same distribution is placed
in the order of the probabilities: below the plotting position p+ of the day's smallest positive body value y+,
y = y+ p / p+. The map stays strictly increasing and positive, with no atom.

Top end. Above the highest plotting position the map continues as a generalized Pareto tail (Pickands 1975;
Balkema and de Haan 1974; Coles 2001) with shape zero, the exponential, whose scale is the mean excess of the day's
window values over their 0.9 quantile (its maximum-likelihood estimate). By memorylessness the excess over the
day's largest value has the same distribution, so the map continues from that value continuously. The shape is
fixed at zero because it cannot be estimated from a 10-year record: fitted to the values above their 0.95 quantile
pooled over the year, it came out at -0.27 to 0.48 in the perennial basins and 1.6 to 2.9 for four of the
intermittent basin's models (scales near zero: the pooled values mix seasons with very different spreads), and a
day's window holds only about 30 values above its 0.9 quantile.

So every value of a series determines its probability, and with it its normal score.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

TAIL_QUANTILE = 0.9


class DayMap:
    def __init__(self, m, s, q):
        self.m, self.s = float(m), float(s)
        q = np.sort(np.asarray(q, float))
        u90 = np.quantile(q, TAIL_QUANTILE)
        exc = q[q > u90] - u90
        sigma = float(exc.mean()) if exc.size else float(np.std(q))   # exponential scale (maximum likelihood)
        pp = (np.arange(q.size) + 0.5) / q.size
        # tied values (rounded records) collapse to one point at their mean plotting position, the
        # mid-distribution (Parzen 2004), so the body is strictly increasing
        self.q, inv = np.unique(q, return_inverse=True)
        self.pp = np.bincount(inv, weights=pp) / np.bincount(inv)
        y = self.m + self.s * self.q
        k = int(np.argmax(y > 0)) if (y > 0).any() else None
        if k is None:
            raise ValueError("a day with no positive value")
        self.kplus = k
        self.pplus, self.yplus = self.pp[k], float(y[k])
        umax = self.q[-1]
        self.xi = 0.0
        self.sig = sigma
        self.umax, self.ptop = umax, self.pp[-1]

    # -------------------------------------------------------------------------------------------------------
    def _gpd_q_sf(self, rc):
        """The tail's excess at survival probability rc (= 1 - r), accurate for tiny rc."""
        rc = np.clip(rc, 1e-300, 1.0)
        if abs(self.xi) < 1e-9:
            return -self.sig * np.log(rc)
        return self.sig / self.xi * (rc ** (-self.xi) - 1.0)

    def _gpd_p(self, x):
        x = np.maximum(x, 0.0)
        if abs(self.xi) < 1e-9:
            return 1.0 - np.exp(-x / self.sig)
        t = np.maximum(1.0 + self.xi * x / self.sig, 0.0)
        return 1.0 - t ** (-1.0 / self.xi)

    def value(self, p, sf=None):
        """y at probability p (array). sf: optionally 1 - p, computed accurately (for the upper tail)."""
        p = np.asarray(p, float)
        out = np.empty(p.shape)
        lo = p < self.pplus
        hi = p > self.ptop
        mid = ~lo & ~hi
        out[lo] = self.yplus * p[lo] / self.pplus
        out[mid] = self.m + self.s * np.interp(p[mid], self.pp, self.q)
        if hi.any():
            one_minus = (1.0 - p[hi]) if sf is None else np.asarray(sf, float)[hi]
            r_c = one_minus / (1.0 - self.ptop)                       # 1 - r, accurately
            out[hi] = self.m + self.s * (self.umax + self._gpd_q_sf(r_c))
        return out

    def value_z(self, z):
        """y at normal score z (the upper tail from the survival function, accurate far out)."""
        z = np.asarray(z, float)
        return self.value(stats.norm.cdf(z), sf=stats.norm.sf(z))

    def prob(self, y):
        """The inverse: P(value <= y) for y >= 0."""
        y = np.asarray(y, float)
        out = np.empty(y.shape)
        ytop = self.m + self.s * self.umax
        lo = y < self.yplus
        hi = y > ytop
        mid = ~lo & ~hi
        out[lo] = np.maximum(y[lo], 0.0) / self.yplus * self.pplus
        body_y = self.m + self.s * self.q[self.kplus:]
        out[mid] = np.interp(y[mid], body_y, self.pp[self.kplus:])
        out[hi] = self.ptop + (1.0 - self.ptop) * self._gpd_p((y[hi] - ytop) / self.s)
        return out

    def kinks_p(self):
        """Probabilities where the map has a kink (the body's plotting positions from p+ upward)."""
        return self.pp[self.kplus:]

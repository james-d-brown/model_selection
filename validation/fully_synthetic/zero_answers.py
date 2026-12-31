"""Known answers with zero flow (intermittent basin).

Construction on day d (generate.Construction, kind 'censored'): latent L = (T, F, G_1..G_k2, e_1..e_m),
independent standard normal; drying noises eta_j independent standard normal.
  model j:      score Z_j = A_j L (unit variance); drying part S_j = a_j T + b_j F; wet when
                W_j = S_j + s_j eta_j >= tau_j(d); wet value h_j(Z_j), dry value 0
  observations: zero when T < c_O(d); otherwise h_O(T)
  censored mode (q0.9): O and the candidate each replaced by max(value, its year 0.9 quantile, zeros included);
                the members are not censored.
Values are on the square-root scale of the generated flows (h: each series' strictly increasing day map).

Answers, the same definitions as for perennial basins, on these series with their zeros:
  free-form  mean over days of I(O; C | Z)  = E[log p(O, C | Z) - log p(O | Z) - log p(C | Z)]
  linear     (sum E[Cov(O, C | Z)])^2 / (sum E[Var(O | Z)] sum E[Var(C | Z)])      (informational)
  nonlinear  1 - sum E[Var(O | Z, C)] / sum E[Var(O | Z)]
"Z" is what the members' series show: a wet member's value fixes its score; a dry member shows only that it is dry.

Computation: exact within each draw, averaged over draws (day uniform, latents from the construction), with a
Monte Carlo standard error. Given the members' Gaussian information, (T, Z_c, S) is Gaussian (S the drying part of
the one drying model involved, a member or the candidate); a drying state is a probit in S, and S given (T, Z_c)
integrates out of it in closed form: Phi(+-(m_S - tau) / sqrt(s^2 + v_S)). What remains is an integral over at most
(T, Z_c), on Gauss-Legendre pieces split where the series have kinks or atoms (c_O, the censoring scores).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats
from scipy.special import log_ndtr

_GX, _GW = np.polynomial.legendre.leggauss(64)
_NSD = 8.0


_TINY = np.finfo(float).tiny


def _phi2(t, z, m2, V2):
    """Bivariate normal density at arrays t, z (broadcast)."""
    det = V2[0, 0] * V2[1, 1] - V2[0, 1] ** 2
    dt, dz = t - m2[0], z - m2[1]
    q = (V2[1, 1] * dt ** 2 - 2 * V2[0, 1] * dt * dz + V2[0, 0] * dz ** 2) / det
    return np.exp(-0.5 * q) / (2 * np.pi * np.sqrt(det))


def _pieces(lo, hi, cuts):
    """Gauss-Legendre nodes on [lo, hi] (arrays, one row each) split at the cut values; zero-width pieces vanish.
    lo, hi: (r,), cuts: list of (r,) or scalars. Returns nodes (r, n), weights (r, n)."""
    edges = [lo] + [np.clip(np.broadcast_to(c, lo.shape), lo, hi) for c in sorted(cuts, key=np.mean)] + [hi]
    edges = np.sort(np.vstack(edges), axis=0)
    X, W = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        X.append(0.5 * (b - a)[:, None] * _GX[None] + 0.5 * (a + b)[:, None])
        W.append(0.5 * (b - a)[:, None] * _GW[None])
    return np.hstack(X), np.hstack(W)


class ZeroBasin:
    def __init__(self, con, censored=False, quantile=0.9):
        f = con.fit
        # the fitted models, then the nulls R1 and R2 (each a non-drying series with its own noise in the latent
        # vector); N0 is independent of everything, so its answers are exactly zero and it is left out here
        self.con = con
        self.a, self.b, self.Cg, self.psi = f._params()
        self.bd = f.b_dry                   # the drying states' loading on the drying error (b: the continuous scores')
        # the coordinate T here is the observations' score O = rho T' + sqrt(w0) X0 (T' the truth the members follow).
        # A member's continuous score a T' + ... = rho a O + sqrt(w0) a V + ..., V the truth's part not in O (unit,
        # independent of O on the day): rho a is its loading on O (as is its drying state's) and V one more common
        # error, followed by every member's continuous score and by no drying state (construction._Fit)
        if f.w0 > 0:
            self.Cg = np.concatenate([self.Cg, (math.sqrt(f.w0) * self.a)[:, :, None]], 2)
            self.a = f.obs_loading()
        self.mf = self.a.shape[1]
        self.k2 = self.Cg.shape[2]
        self.nulls = con.nulls is not None
        self.names = con.names + (["R1", "R2"] if self.nulls else [])
        self.m = self.mf + (2 if self.nulls else 0)
        self.nL = 2 + self.k2 + self.m
        pad = self.m - self.mf
        self.sdry = np.r_[np.exp(f.cs), np.ones(pad)]
        # smoothed zero-state drivers (construction.zero_smooth): the observations are wet where their smoothed truth
        # rO T + sqrt(1 - rO^2) U >= c_O, U independent of every same-day latent; a drying model's common drying
        # error enters its state smoothed, rF F + sqrt(1 - rF^2) U_F, so its drying part is a T + b rF F and the rest
        # joins its drying noise. rO = rF = 1: the construction as first built.
        from validation.fully_synthetic.construction import smoothing
        self.rO = con.obs_smoothing()[0]
        self.rF = smoothing(con.pers["common_1"], con.zero_smooth.get("dry_common", con.zero_smooth.get("dry", 0)))[0]
        # the smoothed common drying error is one series shared by every drying member; its same-day remainder
        # (1 - rF^2) is treated as each member's own noise, which is exact only when one member dries
        if self.rF < 1 and sum(np.max(con.pzero[nm]) > 0 for nm in con.names[1:]) > 1:
            raise NotImplementedError("smoothed drying error with more than one drying member")
        self.sdry_eff = np.c_[np.sqrt(np.exp(f.cs)[None] ** 2 + self.bd ** 2 * (1 - self.rF ** 2)), np.ones((365, pad))]
        pz = np.column_stack([con.pzero[n] for n in self.names])
        self.p0 = pz
        self.cO = stats.norm.ppf(np.clip(pz[:, 0], 1e-15, 1 - 1e-15))
        self.cO[pz[:, 0] <= 0] = -np.inf
        self.dries = (pz[:, 1:] > 0).any(0)
        cj = stats.norm.ppf(np.clip(pz[:, 1:1 + self.mf], 1e-15, 1 - 1e-15))
        self.tau = np.c_[np.sqrt(self.a ** 2 + self.bd ** 2 + self.sdry[None, :self.mf] ** 2) * cj,
                         np.full((365, pad), -np.inf)]
        # models whose zeros censor their own score (construction.zero_own): the state is the score itself
        # (rows: Srow = the score's row), the threshold c_j, no drying noise
        self.own = np.array([n in con.zero_own for n in con.names[1:]] + [False] * pad) & self.dries
        self.cj = np.c_[cj, np.full((365, pad), -np.inf)]
        self.tau[:, self.own] = self.cj[:, self.own]
        self.sdry_eff[:, self.own] = 0.0
        self.sd = np.c_[np.sqrt(self.a ** 2 + self.b ** 2 + np.sum(self.Cg ** 2, 2) + self.psi), np.ones((365, pad))]
        if self.nulls:
            self.i1 = con.names.index(con.nulls["r1_member"]) - 1          # R1's member among the models
            self.w2 = con.r2_weights()[:, 1:]                               # R2's weights on the models' scores
            self.s1, self.s2 = con.nulls["sigma_r1"], con.nulls["sigma_r2"]
            self.dmean = con.dry_score_mean()                              # E[Z_j | dry] per day (drying models)
            self.jS = int(np.flatnonzero(self.dries[:self.mf])[0]) if self.dries[:self.mf].any() else None
            self.jR2 = self.mf + 1
        self.censored = censored
        self.ytau = np.zeros(self.m + 1)
        if censored:
            self.ytau = np.array([self._year_quantile(i, quantile) for i in range(self.m + 1)])
        # each series' score where its value reaches the censoring threshold (or -inf), per day
        self.zcut = np.full((365, self.m + 1), -np.inf)
        if censored:
            for i in range(self.m + 1):
                for d in range(365):
                    self.zcut[d, i] = self._score_at(i, d, self.ytau[i])

    def zsplit(self, d, c):
        """Where the candidate's integrals over its score are split: its censoring score, and (uncensored) the
        threshold of a model whose zeros censor its own score (its value jumps there)."""
        out = [self.zcut[d, c + 1]] if np.isfinite(self.zcut[d, c + 1]) else []
        if self.own[c] and np.isfinite(self.cj[d, c]) and not out:
            out.append(self.cj[d, c])
        return out

    # ---------------------------------------------------------------- series maps and their distributions
    def _dm(self, i, d):
        return self.con.daymap(self.names[i], d)

    def h(self, i, d, z):
        """Value (uncensored, wet) of series i on day d at score z, from its strictly increasing day map; for the
        observations z is T, zero below c_O, and the wet probability is rescaled to the wet days. With a smoothed
        zero driver (rO < 1), the observations' wet value at T, for every T (their zero state is then a probit in T,
        o12)."""
        z = np.asarray(z, float)
        dm = self._dm(i, d)
        if i == 0 and self.rO < 1:
            P = self.con.obs_wet_prob(np.full(z.size, d), z.ravel())
            return dm.value(P, sf=1 - P).reshape(z.shape)
        if (i == 0 or (i > 0 and self.own[i - 1])) and self.p0[d, i] > 0:
            p0 = self.p0[d, i]
            P = np.clip((stats.norm.cdf(z) - p0) / (1 - p0), 0.0, 1.0)
            y = dm.value(P.ravel(), sf=(stats.norm.sf(z) / (1 - p0)).ravel()).reshape(z.shape)
            return np.where(z >= (self.cO[d] if i == 0 else self.cj[d, i - 1]), y, 0.0)
        return dm.value_z(z.ravel()).reshape(z.shape)

    def g(self, i, d, z):
        """Value as observed in the test's mode (censored or not), wet."""
        y = self.h(i, d, z)
        return np.maximum(y, self.ytau[i]) if self.censored else y

    def o12(self, d, t):
        """E[O | T = t] and E[O^2 | T = t] on day d, as observed (censored or not): the wet value g with the wet
        probability, the zero (or the censoring value) otherwise."""
        go = self.g(0, d, t)
        if self.rO >= 1:
            return go, go ** 2
        p0 = self.p0[d, 0]
        if p0 <= 0:
            return go, go ** 2
        c = stats.norm.ppf(p0)
        pO = stats.norm.cdf((self.rO * np.asarray(t, float) - c) / np.sqrt(1 - self.rO ** 2))
        y0 = self.ytau[0] if self.censored else 0.0
        return pO * go + (1 - pO) * y0, pO * go ** 2 + (1 - pO) * y0 ** 2

    def o_cuts(self, d):
        """Where the observations' wet probability turns (smoothed driver): its centre and two widths either side,
        as split points for the T grids."""
        if self.rO >= 1 or self.p0[d, 0] <= 0:
            return []
        c = stats.norm.ppf(self.p0[d, 0]); w = np.sqrt(1 - self.rO ** 2) / self.rO
        return [c / self.rO + q * w for q in (-3, -1.5, 0, 1.5, 3)]

    def o_rows(self, d, t):
        """The observations' (atom, continuous) weights at T = t for the free-form integrals: the atom is the zero
        (or, censored, every value at or below the censoring value)."""
        tcut = self.zcut[d, 0] if self.censored else self.cO[d]
        t = np.asarray(t, float)
        if self.rO >= 1 or self.p0[d, 0] <= 0:
            at = (t < tcut).astype(float)
            return at, 1 - at
        c = stats.norm.ppf(self.p0[d, 0])
        pO = stats.norm.cdf((self.rO * t - c) / np.sqrt(1 - self.rO ** 2))
        cont = pO * ((t >= self.zcut[d, 0]) if self.censored else 1.0)
        return 1 - cont, cont

    def _score_at(self, i, d, y):
        """The score at which series i's wet value reaches y (y >= 0)."""
        p = float(self._dm(i, d).prob(np.array([y]))[0])
        if i == 0 and self.rO < 1:
            tg, G = self.con.obs_wet_cdf()
            if p <= 0:
                return -np.inf
            if p >= 1:
                return np.inf
            return float(np.interp(p, G[d], tg))
        if (i == 0 or self.own[i - 1]) and self.p0[d, i] > 0:
            p = self.p0[d, i] + (1 - self.p0[d, i]) * p
        if p <= 0:
            return -np.inf
        if p >= 1:
            return np.inf
        return float(stats.norm.ppf(p))

    def _year_quantile(self, i, quantile):
        """Year quantile of series i, zeros included: F(y) = mean over days (answers.DAY_WEIGHT) of P(value <= y)."""
        top = max(self._dm(i, d).value(np.array([0.9999]))[0] for d in range(365))
        r2 = self.nulls and self.jS is not None and i - 1 == self.jR2
        ys = np.linspace(0.0, top, 1001 if r2 else 4001)
        F = np.zeros(ys.size)
        from validation.fully_synthetic.answers import DAY_WEIGHT
        for d in range(365):
            wd = DAY_WEIGHT[d]
            pw = self._dm(i, d).prob(ys)
            if r2:
                # R2's score is a two-part mixture over the drying model's state: P(score <= z) =
                # P(row_wet L <= z, W >= tau) + P(row_dry L + off <= z, W < tau), with W = S + s eta
                A, Srow = self.rows(d)
                z = stats.norm.ppf(np.clip(pw, 1e-15, 1 - 1e-15))
                sr = Srow[self.jS]; sw = np.sqrt(sr @ sr + self.sdry_eff[d, self.jS] ** 2); cw = self.tau[d, self.jS] / sw
                tot = np.zeros(z.size)
                for st in (True, False):
                    row, off = self.r2_form(d, A, st)
                    sx = np.sqrt(row @ row); rho = (row @ sr) / (sx * sw)
                    both = stats.multivariate_normal([0, 0], [[1, rho], [rho, 1]]).cdf(
                        np.column_stack([(z - off) / sx, np.full(z.size, cw)]))
                    tot += (stats.norm.cdf((z - off) / sx) - both) if st else both
                F += wd * tot
                continue
            if i == 0 or self.own[i - 1]:
                F += wd * (self.p0[d, i] + (1 - self.p0[d, i]) * pw)
            elif self.dries[i - 1]:
                # P(dry) + P(wet, Z <= z_y): Phi(z) - Phi2(z, c; rho) + P(dry), with W standardized
                j = i - 1
                rho = ((self.a[d, j] ** 2 + self.rF * self.b[d, j] * self.bd[d, j])
                       / (self.sd[d, j] * np.sqrt(self.a[d, j] ** 2 + self.bd[d, j] ** 2 + self.sdry[j] ** 2)))
                c = stats.norm.ppf(self.p0[d, i])
                z = stats.norm.ppf(np.clip(pw, 1e-15, 1 - 1e-15))
                both = stats.multivariate_normal([0, 0], [[1, rho], [rho, 1]]).cdf(np.column_stack([z, np.full(z.size, c)]))
                F += wd * (self.p0[d, i] + (pw - both))
            else:
                F += wd * pw
        F /= DAY_WEIGHT.sum()
        return float(np.interp(quantile, F, ys))

    def kinks(self, i, d):
        """Scores where series i's value has a kink or jump on day d (the day map's plotting positions, the zero
        threshold and the censoring score)."""
        key = (i, d)
        if not hasattr(self, "_kc"):
            self._kc = {}
        if key in self._kc:
            return self._kc[key]
        ps = self._dm(i, d).kinks_p()
        if i == 0 and self.rO < 1:
            tg, G = self.con.obs_wet_cdf()
            z = list(np.interp(np.clip(ps, 1e-12, 1 - 1e-12), G[d], tg))
        elif (i == 0 or self.own[i - 1]) and self.p0[d, i] > 0:
            ps = self.p0[d, i] + (1 - self.p0[d, i]) * ps
            z = list(stats.norm.ppf(np.clip(ps, 1e-15, 1 - 1e-15)))
            if i > 0:
                z.append(self.cj[d, i - 1])
        else:
            z = list(stats.norm.ppf(np.clip(ps, 1e-15, 1 - 1e-15)))
        if i == 0 and np.isfinite(self.cO[d]) and self.rO >= 1:
            z.append(self.cO[d])
        if self.censored and np.isfinite(self.zcut[d, i]):
            z.append(self.zcut[d, i])
        if i == 0:
            z += self.o_cuts(d)
        self._kc[key] = np.unique(z)
        return self._kc[key]

    def fine(self, i, d, lo, hi, width=0.05):
        """Nodes and weights on [lo, hi] for integrals of series i's value against smooth weights: pieces between
        its kinks, split to at most `width`, 3 Gauss-Legendre points each."""
        kz = self.kinks(i, d)
        e = np.r_[lo, kz[(kz > lo) & (kz < hi)], hi]
        k = np.maximum(1, np.ceil(np.diff(e) / width).astype(int))
        a = np.concatenate([e[j] + (e[j + 1] - e[j]) * np.arange(k[j]) / k[j] for j in range(e.size - 1)])
        b = np.concatenate([e[j] + (e[j + 1] - e[j]) * np.arange(1, k[j] + 1) / k[j] for j in range(e.size - 1)])
        x3, w3 = np.polynomial.legendre.leggauss(3)
        return ((0.5 * (b - a)[:, None] * x3 + 0.5 * (a + b)[:, None]).ravel(),
                (0.5 * (b - a)[:, None] * w3).ravel())

    # ---------------------------------------------------------------- one day's Gaussian structure
    def rows(self, d):
        mf = self.mf
        A = np.zeros((self.m, self.nL)); Srow = np.zeros((self.m, self.nL))
        A[:mf, 0], A[:mf, 1] = self.a[d], self.b[d]
        A[:mf, 2:2 + self.k2] = self.Cg[d]
        A[np.arange(mf), 2 + self.k2 + np.arange(mf)] = np.sqrt(self.psi[d])
        A[:mf] /= self.sd[d, :mf][:, None]
        Srow[:mf, 0], Srow[:mf, 1] = self.a[d], self.bd[d] * self.rF
        own = np.flatnonzero(self.own[:mf])
        Srow[own] = A[own]                               # own-score zeros: the state is the (unit) score
        if self.nulls:                                   # R1 = (member + s1 e1) / norm, R2 = (w . models + s2 e2) / norm
            e1, e2 = np.zeros(self.nL), np.zeros(self.nL)
            e1[2 + self.k2 + mf], e2[2 + self.k2 + mf + 1] = 1.0, 1.0
            A[mf] = (A[self.i1] + self.s1 * e1) / np.sqrt(1 + self.s1 ** 2)
            A[mf + 1] = (self.w2[d] @ A[:mf] + self.s2 * e2) / np.sqrt(1 + self.s2 ** 2)
        return A, Srow

    def r2_form(self, d, A, state_wet):
        """R2's row and offset when the drying model is wet or dry: on a dry day its score enters R2's mean as its
        expected score given dry, a constant of the day."""
        if self.jS is None or state_wet:
            return A[self.jR2], 0.0
        k2 = np.sqrt(1 + self.s2 ** 2)
        row = A[self.jR2] - self.w2[d, self.jS] * A[self.jS] / k2
        return row, self.w2[d, self.jS] * self.dmean[d, self.jS] / k2

    def draw(self, rng, n):
        days = rng.permutation(np.resize(np.arange(365), n))       # days stratified: each equally often
        L = rng.standard_normal((n, self.nL)); eta = rng.standard_normal((n, self.m))
        Zs = np.empty((n, self.m)); wet = np.empty((n, self.m), bool)
        for d in np.unique(days):
            sel = days == d; A, Srow = self.rows(d)
            Zs[sel] = L[sel] @ A.T
            W = L[sel] @ Srow.T + self.sdry_eff[d][None] * eta[sel]
            wet[sel] = np.where(self.dries[None], W >= self.tau[d][None], True)
            if self.nulls and self.jS is not None:                 # R2 as the members show: dry days use E[Z | dry]
                row, off = self.r2_form(d, A, False)
                dry = ~wet[sel, self.jS]
                Zs[np.flatnonzero(sel)[dry], self.jR2] = L[sel][dry] @ row + off
        return days, L, Zs, wet

    # ---------------------------------------------------------------- the conditional structure of one test
    class _Cond:
        pass

    def condition(self, d, members, c, Zs, wet):
        """Posterior of (T, Z_c, S) given the members' scores (wet ones), plus the probit weight of a drying member's
        state and the candidate's wet-probability function."""
        A, Srow = self.rows(d)
        obs = [j for j in members if wet[j]]
        drymem = [j for j in members if self.dries[j]]
        dj = drymem[0] if drymem else (c if self.dries[c] else None)
        Bu = np.vstack([np.eye(self.nL)[0], A[c], Srow[dj] if dj is not None else np.zeros(self.nL)])
        if obs:
            Ao = A[obs]
            K = np.linalg.solve(Ao @ Ao.T, Ao).T
            mu = K @ Zs[obs]; Sig = np.eye(self.nL) - K @ Ao
        else:
            mu, Sig = np.zeros(self.nL), np.eye(self.nL)
        k = self._Cond()
        k.m3, k.V3 = Bu @ mu, Bu @ Sig @ Bu.T
        k.m2, k.V2 = k.m3[:2], k.V3[:2, :2]
        k.gS = np.linalg.solve(k.V2, k.V3[2, :2])
        k.vS = max(k.V3[2, 2] - k.V3[2, :2] @ k.gS, 0.0)
        k.member = None
        if drymem:
            j = drymem[0]; k.member = (1.0 if wet[j] else -1.0, self.tau[d, j], self.sdry_eff[d, j])
        k.cand = (self.tau[d, c], self.sdry_eff[d, c]) if self.dries[c] else None
        k.d, k.c = d, c
        return k

    def _mS(self, k, t, z):
        return k.m3[2] + k.gS[0] * (t - k.m3[0]) + k.gS[1] * (z - k.m3[1])

    def _w0(self, k, t, z):
        if k.member is None:
            return 1.0
        sg, tj, sj = k.member
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.exp(log_ndtr(sg * (self._mS(k, t, z) - tj) / np.sqrt(sj ** 2 + k.vS)))

    def _pw(self, k, t, z):
        if getattr(k, "fixed_pw", None) is not None:              # the candidate's state fixed by a mixture component
            return k.fixed_pw
        if k.cand is None:
            return 1.0
        tc, sc = k.cand
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.exp(log_ndtr((self._mS(k, t, z) - tc) / np.sqrt(sc ** 2 + k.vS)))

    def integ(self, k, tspec, zspec, funcs):
        """Integrals of phi2(t, z) w0(t, z) cfac(t, z) f(t, z) over the T and Z_c sets given:
        tspec: ('pt', t) or ('lt', t_cut) or None (all); zspec: ('pt', z) or ('atom',) or None (all).
        cfac: 1 for zspec None; pw at a wet point; P(candidate shows its atom) for 'atom'.
        funcs: list of callables f(t, z) -> array; returns their integrals."""
        d, c = k.d, k.c
        zc = self.zcut[d, c + 1]                              # candidate's censoring score (or -inf)
        tcuts = [self.cO[d]] + ([self.zcut[d, 0]] if self.censored else [])
        tcuts = [x for x in tcuts if np.isfinite(x)]
        # T nodes
        if tspec is not None and tspec[0] == 'pt':
            T = np.array([[tspec[1]]]); wT = np.array([[1.0]])
        else:
            if zspec is not None and zspec[0] == 'pt':
                bt = k.V2[0, 1] / k.V2[1, 1]; mt = k.m2[0] + bt * (zspec[1] - k.m2[1])
                st = np.sqrt(max(k.V2[0, 0] - bt * k.V2[0, 1], 1e-14))
            else:
                mt, st = k.m2[0], np.sqrt(k.V2[0, 0])
            lo, hi = mt - _NSD * st, mt + _NSD * st
            if tspec is not None:                              # 'lt'
                hi = min(hi, tspec[1])
            if hi <= lo:
                return [0.0 for _ in funcs]
            T, wT = _pieces(np.array([lo]), np.array([hi]), tcuts)
        T, wT = T.ravel(), wT.ravel()
        # Z_c nodes given each T node
        if zspec is not None and zspec[0] == 'pt':
            Zn = np.full((T.size, 1), zspec[1]); wZ = np.ones((T.size, 1))
        else:
            bc = k.V2[0, 1] / k.V2[0, 0]; mc = k.m2[1] + bc * (T - k.m2[0])
            sc = np.sqrt(max(k.V2[1, 1] - bc * k.V2[0, 1], 1e-14))
            lo, hi = mc - _NSD * sc, mc + _NSD * sc
            cuts = self.zsplit(d, c)
            Zn, wZ = _pieces(lo, hi, cuts)
        Tn = np.broadcast_to(T[:, None], Zn.shape)
        base = _phi2(Tn, Zn, k.m2, k.V2) * wT[:, None] * wZ * self._w0(k, Tn, Zn)
        if zspec is not None:
            pw = self._pw(k, Tn, Zn)
            if zspec[0] == 'pt':
                base = base * pw
            else:                                              # the candidate's atom
                below = (Zn < zc) if self.censored else np.zeros(Zn.shape, bool)
                base = base * ((1 - pw) + pw * below) if k.cand is not None else base * below
        return [float(np.sum(base * f(Tn, Zn))) for f in funcs]

    def ff_exact(self, k, nn=None):
        """I(O; C | the members' information) for one draw, exact: a rectangular grid over (T, Z_c), split at the
        kinks and atoms; O shows an atom below its cut, C an atom when dry or below its censoring score."""
        d, c = k.d, k.c
        zc = self.zcut[d, c + 1]
        tcut = self.zcut[d, 0] if self.censored else (self.cO[d] if self.rO >= 1 else -np.inf)
        sT, sZ = np.sqrt(k.V2[0, 0]), np.sqrt(k.V2[1, 1])
        t, wt = _pieces(np.array([k.m2[0] - _NSD * sT]), np.array([k.m2[0] + _NSD * sT]),
                        ([tcut] if np.isfinite(tcut) else []) + self.o_cuts(d))
        z, wz = _pieces(np.array([k.m2[1] - _NSD * sZ]), np.array([k.m2[1] + _NSD * sZ]),
                        self.zsplit(d, c))
        t, wt, z, wz = t.ravel(), wt.ravel(), z.ravel(), wz.ravel()
        Tn, Zn = np.meshgrid(t, z, indexing="ij")
        P = _phi2(Tn, Zn, k.m2, k.V2) * self._w0(k, Tn, Zn)
        pw = self._pw(k, Tn, Zn) * np.ones_like(P)
        below = (Zn < zc) if self.censored else np.zeros(P.shape, bool)
        Pc = P * pw * ~below                                   # candidate shown continuous
        Pa = P * (1 - pw + pw * below)                         # candidate at its atom
        aO, cO = self.o_rows(d, t)                             # observations at their atom / continuous, per T node
        # joint over (O row, C column): O atom row + continuous rows; C atom column + continuous columns
        Jcc = Pc * cO[:, None]                                 # densities
        Jca = (Pa * cO[:, None]) @ wz                          # (rows,)
        Jac = (wt * aO) @ Pc                                   # (cols,)
        Jaa = (wt * aO) @ Pa @ wz
        E0 = wt @ P @ wz
        wr, wc = wt, wz
        Jo_c = Jcc @ wc + Jca                                  # O continuous rows' marginals
        Jo_a = Jac @ wc + Jaa
        Jc_c = wr @ Jcc + Jac                                  # C continuous columns' marginals
        Jc_a = wr @ Jca + Jaa
        def term(J, a, b):
            J = np.asarray(J, float)
            with np.errstate(divide="ignore", invalid="ignore"):
                # a sum of logarithms, not the log of a product: the grid's far nodes carry subnormal densities,
                # whose product with E0 underflows to zero (log 0 = -inf on a draw with a dry member)
                v = J * (np.log(J) + np.log(E0) - np.log(a) - np.log(b))
            # a subnormal joint weight (far grid nodes) can sit on a marginal that rounds to zero: its term is
            # below 1e-300 either way, so it is set to zero rather than left as -inf
            return np.where((J > _TINY) & np.isfinite(v), v, 0.0)
        I = (wr @ term(Jcc, Jo_c[:, None], Jc_c[None, :]) @ wc + wr @ term(Jca, Jo_c, Jc_a)
             + term(Jac, Jo_a, Jc_c) @ wc + float(term(Jaa, Jo_a, Jc_a)))
        return float(I / E0)

    def _ranges(self, k):
        sT, sZ = np.sqrt(k.V2[0, 0]), np.sqrt(k.V2[1, 1])
        return (k.m2[0] - _NSD * sT, k.m2[0] + _NSD * sT), (k.m2[1] - _NSD * sZ, k.m2[1] + _NSD * sZ)

    def _zcond(self, k, T):
        """Coarse nodes of Z_c given each T (rows), split at the candidate's censoring score."""
        bc = k.V2[0, 1] / k.V2[0, 0]; mc = k.m2[1] + bc * (T - k.m2[0])
        sc = np.sqrt(max(k.V2[1, 1] - bc * k.V2[0, 1], 1e-14))
        zc = self.zcut[k.d, k.c + 1]
        return _pieces(mc - _NSD * sc, mc + _NSD * sc, self.zsplit(k.d, k.c))

    def _tcond(self, k, Zv):
        bt = k.V2[0, 1] / k.V2[1, 1]; mt = k.m2[0] + bt * (Zv - k.m2[1])
        st = np.sqrt(max(k.V2[0, 0] - bt * k.V2[0, 1], 1e-14))
        return _pieces(mt - _NSD * st, mt + _NSD * st, [])

    def moments(self, k):
        """E[O], E[O^2], E[C], E[C^2], E[OC] given the members' information; O's value integrated on its kink nodes
        (T fine, Z_c coarse given T), C's on its kink nodes (Z_c fine, T coarse given Z_c), and E[OC] through
        M(z) = int O(t) w(t, z) dt, smooth in z, on a uniform z grid splined onto C's kink nodes."""
        from scipy.interpolate import CubicSpline
        d, c = k.d, k.c
        # (the candidate's value is integrated out exactly; its draw is not needed)
        (tlo, thi), (zlo, zhi) = self._ranges(k)
        ydry = self.ytau[c + 1] if self.censored else 0.0
        # O side
        tf, wtf = self.fine(0, d, tlo, thi)
        Zn, wZ = self._zcond(k, tf)
        Tn = np.broadcast_to(tf[:, None], Zn.shape)
        Wt = _phi2(Tn, Zn, k.m2, k.V2) * wtf[:, None] * wZ * self._w0(k, Tn, Zn)
        wt_row = Wt.sum(1); go, go2 = self.o12(d, tf)
        E0 = wt_row.sum(); Eo = wt_row @ go / E0; Eo2 = wt_row @ go2 / E0
        # C side
        zf, wzf = self.fine(c + 1, d, zlo, zhi)
        Tc, wT = self._tcond(k, zf)
        Zc = np.broadcast_to(zf[:, None], Tc.shape)
        Wz = _phi2(Tc, Zc, k.m2, k.V2) * wzf[:, None] * wT * self._w0(k, Tc, Zc)
        pw = self._pw(k, Tc, Zc) * np.ones_like(Wz)
        gc = self.g(c + 1, d, zf)
        E0c = Wz.sum()
        Ec = ((Wz * pw).sum(1) @ gc + ydry * (Wz * (1 - pw)).sum()) / E0c
        Ec2 = ((Wz * pw).sum(1) @ gc ** 2 + ydry ** 2 * (Wz * (1 - pw)).sum()) / E0c
        # E[OC] and E[Var(O | Z, C)]: on Gauss-Legendre z nodes (split at C's censoring score), with O on its kink nodes,
        #   M1(z) = int O(t) w pw dt, D1(z) = int w pw dt (C wet at z), M2, D2 the same with (1 - pw) (C dry);
        # these are smooth in z, so M1, M2 are splined onto C's kink nodes for E[OC]
        zcut = self.zcut[d, c + 1]
        zg, wzg = _pieces(np.array([zlo]), np.array([zhi]), self.zsplit(d, c))
        zg, wzg = zg.ravel(), wzg.ravel()
        keep = wzg > 0; zg, wzg = zg[keep], wzg[keep]                 # zero-width pieces (cut at an end) drop out
        Tg = np.broadcast_to(tf[None, :], (zg.size, tf.size)); Zg = np.broadcast_to(zg[:, None], Tg.shape)
        Wg = _phi2(Tg, Zg, k.m2, k.V2) * self._w0(k, Tg, Zg) * wtf[None, :]
        pg = self._pw(k, Tg, Zg) * np.ones_like(Wg)
        M1 = (Wg * pg) @ go; M2 = (Wg * (1 - pg)) @ go
        D1 = (Wg * pg).sum(1); D2 = (Wg * (1 - pg)).sum(1)
        Eoc = self._eoc(k, tf, wtf, go, zf, wzf, gc, ydry) / E0
        cont = (zg >= zcut) if self.censored else np.ones(zg.size, bool)
        Nat = wzg @ M2 + wzg[~cont] @ M1[~cont]; Pat = wzg @ D2 + wzg[~cont] @ D1[~cont]
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(D1 > 0, M1 ** 2 / D1, 0.0)
        EE = (wzg[cont] @ q[cont] + (Nat ** 2 / Pat if Pat > 0 else 0.0)) / E0
        evc = Eo2 - EE
        return dict(cov=Eoc - Eo * Ec, vo=Eo2 - Eo ** 2, evc=evc, vc=Ec2 - Ec ** 2, E0=E0, E0c=E0c, Eo=Eo, Ec=Ec)

    def _eoc(self, k, tf, wtf, go, zf, wzf, gc, ydry, block=256):
        """The unnormalized E[OC]: O on its kink nodes tf, C on its kink nodes zf, the joint weight evaluated on
        the full product of the two (28 Dec: replaces a cubic spline of int O w dt from coarse Gauss-Legendre z nodes,
        whose interpolation error reached 1.6% of the covariance); in blocks of z nodes to bound memory."""
        tot = 0.0
        for s0 in range(0, zf.size, block):
            z = zf[s0:s0 + block]
            Tg = np.broadcast_to(tf[None, :], (z.size, tf.size)); Zg = np.broadcast_to(z[:, None], Tg.shape)
            Wg = _phi2(Tg, Zg, k.m2, k.V2) * self._w0(k, Tg, Zg) * wtf[None, :]
            pg = self._pw(k, Tg, Zg) * np.ones_like(Wg)
            m1, m2 = (Wg * pg) @ go, (Wg * (1 - pg)) @ go
            tot += wzf[s0:s0 + block] @ (gc[s0:s0 + block] * m1) + ydry * wzf[s0:s0 + block] @ m2
        return tot

    def var_o_given_c(self, k, zc_val):
        """Var(O | the members' information, C), C at a wet value with score zc_val or (None) at its atom."""
        d, c = k.d, k.c
        (tlo, thi), _ = self._ranges(k)
        if zc_val is not None:
            bt = k.V2[0, 1] / k.V2[1, 1]; mt = k.m2[0] + bt * (zc_val - k.m2[1])
            st = np.sqrt(max(k.V2[0, 0] - bt * k.V2[0, 1], 1e-14))
            tf, wtf = self.fine(0, d, mt - _NSD * st, mt + _NSD * st)
            w = stats.norm.pdf(tf, mt, st) * wtf * self._w0(k, tf, zc_val) * self._pw(k, tf, zc_val)
        else:
            tf, wtf = self.fine(0, d, tlo, thi)
            Zn, wZ = self._zcond(k, tf)
            Tn = np.broadcast_to(tf[:, None], Zn.shape)
            pw = self._pw(k, Tn, Zn)
            below = (Zn < self.zcut[d, c + 1]) if self.censored else np.zeros(Zn.shape, bool)
            atom = ((1 - pw) + pw * below) if k.cand is not None else below * 1.0
            w = (_phi2(Tn, Zn, k.m2, k.V2) * wZ * self._w0(k, Tn, Zn) * atom).sum(1) * wtf
        go, go2 = self.o12(d, tf); w = w / w.sum()
        return float(w @ go2 - (w @ go) ** 2)

    # ---------------------------------------------------------------- tests involving R2: a mixture over the
    # drying model's state. R2's relation to the latent variables differs on the drying model's dry and wet days, so
    # given what the members show, the posterior is a two-part mixture: each part is the calculation above with
    # the state known, weighted by the density of the shown values and the state's probability under that part.
    def needs_mixture(self, c, members):
        return self.nulls and self.jS is not None and (c == self.jR2 or self.jR2 in members)

    def condition_mix(self, d, members, c, Zs, wet):
        """[(log weight, component)] over the drying model's states consistent with what is shown."""
        A, Srow = self.rows(d)
        jS = self.jS
        states = [bool(wet[jS])] if jS in members else [True, False]
        out = []
        for st in states:
            row, off = self.r2_form(d, A, st)
            As = A.copy(); As[self.jR2] = row
            obs = [j for j in members if (wet[j] if j != self.jR2 else True)]
            y = np.array([Zs[j] - (off if j == self.jR2 else 0.0) for j in obs])
            if obs:
                Ao = As[obs]
                Cov = Ao @ Ao.T
                K = np.linalg.solve(Cov, Ao).T
                mu = K @ y; Sig = np.eye(self.nL) - K @ Ao
                sgn, ld = np.linalg.slogdet(Cov)
                logd = -0.5 * (y @ np.linalg.solve(Cov, y) + ld + len(obs) * np.log(2 * np.pi))
            else:
                mu, Sig, logd = np.zeros(self.nL), np.eye(self.nL), 0.0
            Bu = np.vstack([np.eye(self.nL)[0], As[c], Srow[jS]])
            k = self._Cond()
            k.m3, k.V3 = Bu @ mu, Bu @ Sig @ Bu.T
            if c == self.jR2:
                k.m3 = k.m3 + np.array([0.0, off, 0.0])
            k.m2, k.V2 = k.m3[:2], k.V3[:2, :2]
            k.gS = np.linalg.solve(k.V2, k.V3[2, :2])
            k.vS = max(k.V3[2, 2] - k.V3[2, :2] @ k.gS, 0.0)
            k.member = (1.0 if st else -1.0, self.tau[d, jS], self.sdry_eff[d, jS])   # the state, as a probit event
            k.cand = None
            k.fixed_pw = (1.0 if st else 0.0) if c == jS else None
            k.d, k.c = d, c
            out.append((logd, k))
        return out

    def _union(self, ks):
        (t0, t1), (z0, z1) = self._ranges(ks[0])
        for k in ks[1:]:
            (a, b), (e, f) = self._ranges(k)
            t0, t1, z0, z1 = min(t0, a), max(t1, b), min(z0, e), max(z1, f)
        return (t0, t1), (z0, z1)

    def moments_mix(self, comps):
        """moments() for a mixture of components [(log weight, k)], all integrals on common nodes."""
        from scipy.interpolate import CubicSpline
        ks = [k for _, k in comps]
        lw = np.array([l for l, _ in comps]); a = np.exp(lw - lw.max())
        d, c = ks[0].d, ks[0].c
        (tlo, thi), (zlo, zhi) = self._union(ks)
        ydry = self.ytau[c + 1] if self.censored else 0.0
        tf, wtf = self.fine(0, d, tlo, thi)
        go, go2 = self.o12(d, tf)
        zf, wzf = self.fine(c + 1, d, zlo, zhi)
        gc = self.g(c + 1, d, zf)
        zcut = self.zcut[d, c + 1]
        zg, wzg = _pieces(np.array([zlo]), np.array([zhi]), self.zsplit(d, c))
        zg, wzg = zg.ravel(), wzg.ravel()
        keep = wzg > 0; zg, wzg = zg[keep], wzg[keep]
        U = np.zeros(7); M1 = np.zeros(zg.size); M2 = np.zeros(zg.size); D1 = np.zeros(zg.size); D2 = np.zeros(zg.size)
        for ai, k in zip(a, ks):
            Zn, wZ = self._zcond(k, tf)
            Tn = np.broadcast_to(tf[:, None], Zn.shape)
            wt_row = (_phi2(Tn, Zn, k.m2, k.V2) * wtf[:, None] * wZ * self._w0(k, Tn, Zn)).sum(1)
            Tc, wT = self._tcond(k, zf)
            Zc = np.broadcast_to(zf[:, None], Tc.shape)
            Wz = _phi2(Tc, Zc, k.m2, k.V2) * wzf[:, None] * wT * self._w0(k, Tc, Zc)
            pw = self._pw(k, Tc, Zc) * np.ones_like(Wz)
            Tg = np.broadcast_to(tf[None, :], (zg.size, tf.size)); Zg = np.broadcast_to(zg[:, None], Tg.shape)
            Wg = _phi2(Tg, Zg, k.m2, k.V2) * self._w0(k, Tg, Zg) * wtf[None, :]
            pg = self._pw(k, Tg, Zg) * np.ones_like(Wg)
            m1, m2 = (Wg * pg) @ go, (Wg * (1 - pg)) @ go
            eoc = self._eoc(k, tf, wtf, go, zf, wzf, gc, ydry)
            U += ai * np.array([wt_row.sum(), wt_row @ go, wt_row @ go2,
                                Wz.sum(), (Wz * pw).sum(1) @ gc + ydry * (Wz * (1 - pw)).sum(),
                                (Wz * pw).sum(1) @ gc ** 2 + ydry ** 2 * (Wz * (1 - pw)).sum(), eoc])
            M1 += ai * m1; M2 += ai * m2; D1 += ai * (Wg * pg).sum(1); D2 += ai * (Wg * (1 - pg)).sum(1)
        E0, E0c = U[0], U[3]
        Eo, Eo2, Ec, Ec2, Eoc = U[1] / E0, U[2] / E0, U[4] / E0c, U[5] / E0c, U[6] / E0
        cont = (zg >= zcut) if self.censored else np.ones(zg.size, bool)
        Nat = wzg @ M2 + wzg[~cont] @ M1[~cont]; Pat = wzg @ D2 + wzg[~cont] @ D1[~cont]
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(D1 > 0, M1 ** 2 / D1, 0.0)
        EE = (wzg[cont] @ q[cont] + (Nat ** 2 / Pat if Pat > 0 else 0.0)) / E0
        return dict(cov=Eoc - Eo * Ec, vo=Eo2 - Eo ** 2, evc=Eo2 - EE, vc=Ec2 - Ec ** 2, E0=E0, E0c=E0c, Eo=Eo,
                    Ec=Ec)

    def ff_mix(self, comps):
        """ff_exact() for a mixture of components, on one rectangular grid."""
        ks = [k for _, k in comps]
        lw = np.array([l for l, _ in comps]); a = np.exp(lw - lw.max())
        d, c = ks[0].d, ks[0].c
        zc = self.zcut[d, c + 1]
        tcut = self.zcut[d, 0] if self.censored else (self.cO[d] if self.rO >= 1 else -np.inf)
        (tlo, thi), (zlo, zhi) = self._union(ks)
        t, wt = _pieces(np.array([tlo]), np.array([thi]), ([tcut] if np.isfinite(tcut) else []) + self.o_cuts(d))
        z, wz = _pieces(np.array([zlo]), np.array([zhi]), self.zsplit(d, c))
        t, wt, z, wz = t.ravel(), wt.ravel(), z.ravel(), wz.ravel()
        Tn, Zn = np.meshgrid(t, z, indexing="ij")
        below = (Zn < zc) if self.censored else np.zeros(Tn.shape, bool)
        P = np.zeros(Tn.shape); Pc = np.zeros(Tn.shape); Pa = np.zeros(Tn.shape)
        for ai, k in zip(a, ks):
            Pk = ai * _phi2(Tn, Zn, k.m2, k.V2) * self._w0(k, Tn, Zn)
            pw = self._pw(k, Tn, Zn) * np.ones_like(Pk)
            P += Pk; Pc += Pk * pw * ~below; Pa += Pk * (1 - pw + pw * below)
        aO, cO = self.o_rows(d, t)
        Jcc = Pc * cO[:, None]; Jca = (Pa * cO[:, None]) @ wz; Jac = (wt * aO) @ Pc; Jaa = (wt * aO) @ Pa @ wz
        E0 = wt @ P @ wz
        wr, wc = wt, wz
        Jo_c = Jcc @ wc + Jca; Jo_a = Jac @ wc + Jaa
        Jc_c = wr @ Jcc + Jac; Jc_a = wr @ Jca + Jaa
        def term(J, x, y):
            J = np.asarray(J, float)
            with np.errstate(divide="ignore", invalid="ignore"):
                v = J * (np.log(J) + np.log(E0) - np.log(x) - np.log(y))      # as in ff_exact: no underflow
            # a subnormal joint weight (far grid nodes) can sit on a marginal that rounds to zero: its term is
            # below 1e-300 either way, so it is set to zero rather than left as -inf
            return np.where((J > _TINY) & np.isfinite(v), v, 0.0)
        I = (wr @ term(Jcc, Jo_c[:, None], Jc_c[None, :]) @ wc + wr @ term(Jca, Jo_c, Jc_a)
             + term(Jac, Jo_a, Jc_c) @ wc + float(term(Jaa, Jo_a, Jc_a)))
        return float(I / E0)

    # ---------------------------------------------------------------- one test
    def test(self, c, members, n=2000, seed=0):
        members = list(members)
        rng = np.random.default_rng(seed)
        days, L, Zs, wet = self.draw(rng, n)
        one = lambda t, z: np.ones_like(t)
        out = np.zeros((n, 5))                                 # cov, var O, var C, var O | C, log ratio
        mix = self.needs_mixture(c, members)
        for r in range(n):
            d = days[r]
            if mix:
                comps = self.condition_mix(d, members, c, Zs[r], wet[r])
                mom = self.moments_mix(comps)
                out[r, 4] = self.ff_mix(comps)
            else:
                k = self.condition(d, members, c, Zs[r], wet[r])
                mom = self.moments(k)
                out[r, 4] = self.ff_exact(k)
            out[r, :3] = mom["cov"], mom["vo"], mom["vc"]
            out[r, 3] = mom["evc"]                             # E[Var(O | Z, C)] over C given Z, exact
        cov, vo, vc, voc, lr = out.T
        from validation.fully_synthetic.answers import DAY_WEIGHT
        w = DAY_WEIGHT[days]                                   # the days as the record holds them
        m = lambda x: float(np.sum(w * x) / np.sum(w))

        def se(x):                                             # standard error of a weighted mean over stratified days
            v = sum(np.sum(w[days == d]) ** 2 * np.var(x[days == d], ddof=1) / np.sum(days == d)
                    for d in np.unique(days))
            return float(np.sqrt(v) / np.sum(w))
        res = dict(n=n)
        res["free_form"], res["free_form_se"] = m(lr), se(lr)
        rr = m(voc) / m(vo)
        res["nonlinear"] = float(1 - rr)
        res["nonlinear_se"] = se(voc - rr * vo) / m(vo)
        r_ = m(cov) / np.sqrt(m(vo) * m(vc))
        gr = cov / np.sqrt(m(vo) * m(vc)) - 0.5 * r_ * (vo / m(vo) + vc / m(vc))
        res["linear"] = float(r_ ** 2)
        res["linear_se"] = 2 * abs(r_) * se(gr)
        res["raw"] = out
        return res

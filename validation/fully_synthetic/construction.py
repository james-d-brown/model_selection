"""The fully synthetic constructions of Appendix G (G.5.3): one per testbed basin, read from
data/constructions/<gauge>.npz, which holds everything, so nothing here reads the fitting code or the data.

Same-day structure. On each calendar day d the normal scores of the observations and the members are jointly normal,
N(0, M0(d)): the observations' score is the truth T, and member j's is
    Z_j = (a_j(d) T + sum_k B_jk(d) F_k + sqrt(psi_j(d)) e_j) / sd_j(d),
with common errors F_k and own errors e_j (a factor model). The known answers use only this law and the day maps.

Dependence through time. A periodic lag-one transition of the scores (SPARTA type; Tsoukalas, Efstratiadis and
Makropoulos 2018): Z_t = A_d Z_t-1 + L_d e_t, with L_d L_d' = M0(d) - A_d M0(d-1) A_d', so each day's law stays
N(0, M0(d)) exactly. 29 February shares 28 February's calendar day and repeats its scores.

Zero flow (11124500). The observations, and SAC-SMA (the channel-loss form), are zero on the days when their own score
is below the day's threshold Phi^-1(p0(d)) (the parent-Gaussian form of intermittency; Papalexiou 2018); their wet
values come from their wet-day distributions.

Nulls (G.5.3). R1 is a member's score plus independent noise, R2 the members' mean score (as their series show them)
plus independent noise, N0 an independent draw of the observations' score; each noise has the observations' own
lag-1 persistence.

Flows. y = the series' day map at the score's probability (flowmap.DayMap: the day's window of deseasonalized values
within +-15 days, strictly increasing, with a positive low end and an exponential top end; for a series with zero
flow, the probability is rescaled to its wet days); flow = y^2, zero when dry.

Some helpers (smoothing, obs_parts, obs_wet_cdf) serve zero states driven by smoothed latents, which the answers in
zero_answers.py still support; every committed construction censors its own scores, so they reduce to the identity.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

from validation.fully_synthetic.flowmap import DayMap

N_DAYS = 365
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "constructions")     # the committed constructions, <gauge>.npz
GROUP_A = ["SAC_SMA", "VIC_basin", "mHm_basin", "HBV_ub", "q_sim_fuse_900"]
BASINS = ["01139000", "03140000", "07060710", "11124500", "12447390"]


def ar_parts(spec):
    """A latent's AR(1) parts as (variance weight, coefficient) pairs; spec is a two_ar spec or already a list."""
    if isinstance(spec, dict) and "parts" in spec:
        return [(float(w), float(p)) for w, p in spec["parts"]]
    if isinstance(spec, dict):
        return [(spec["w_fast"], spec["phi_fast"]), (1 - spec["w_fast"], spec["phi_slow"])]
    return list(spec)


def smoothing(spec, tau, kmax=4000):
    """(r, sd) for a unit-variance sum of AR(1) parts X (a two_ar spec, or (weight, coefficient) pairs) smoothed over
    tau days: r = corr(smoothed X, X) at the same time step and sd the smoothed series' stationary standard deviation.
    The smoothed copy, rescaled, is r X + sqrt(1 - r^2) U on each day, with U independent of every same-day latent (it
    depends only on X's past)."""
    if tau <= 0:
        return 1.0, 1.0
    a = math.exp(-1.0 / tau)
    k = np.arange(kmax)
    w = (1 - a) * a ** k
    cov = 0.0
    var = 0.0
    for wt, phi in ar_parts(spec):
        cov += wt * float(np.sum(w * phi ** k))
        var += wt * (1 - a) ** 2 * (1 + a * phi) / ((1 - a ** 2) * (1 - a * phi))
    sd = math.sqrt(var)
    return cov / sd, sd


def _w0_value(w0):
    """The fast part's weight: a number, or one per calendar day (an array of N_DAYS; constant arrays become numbers)."""
    a = np.asarray(w0, float)
    if a.ndim == 0:
        return float(a)
    if a.shape != (N_DAYS,):
        raise ValueError("a seasonal fast part needs one weight per calendar day")
    return float(a[0]) if np.all(a == a[0]) else a.copy()


class _Fit:
    """The same-day structure. a: each member's loading on the truth T it follows. The observations' score is
    O = rho T + sqrt(w0) X0, rho = sqrt(1 - w0), with X0 the fast part no member follows (w0 = 0: O = T), so a member's
    correlation-scale loading on O is rho a (obs_loading). In the intermittent basin a drying model's state
    W = rho a O + b F + s eta follows O. In the Gaussian kind w0 may change with the calendar day (an array of
    N_DAYS): O = rho(d) T + sqrt(w0(d)) X0 is still N(0, 1) on every day; rho is then an array too."""
    def __init__(self, z, kind, w0=0.0):
        self.kind, self.w0 = kind, _w0_value(w0)
        if np.ndim(self.w0) and kind != "gaussian":
            raise ValueError("a seasonal fast part is implemented for the Gaussian kind only")
        self.rho = np.sqrt(1 - self.w0) if np.ndim(self.w0) else math.sqrt(1 - self.w0)
        self.a, self.psi = z["a"], z["psi"]
        if kind == "gaussian":
            self.B = z["B"]
        else:
            self.b, self.Cg, self.cs = z["b"], z["Cg"], z["cs"]
            # the drying states' own loading on the drying error (as first fitted; b: the continuous scores')
            self.b_dry = z["b_dry"] if "b_dry" in z else self.b

    def day_params(self):
        return self.a, self.B, self.psi

    def _params(self):
        return self.a, self.b, self.Cg, self.psi

    def rho_day(self):
        """rho on each calendar day, (N_DAYS,)."""
        return np.broadcast_to(np.asarray(self.rho, float), (N_DAYS,))

    def obs_loading(self):
        return self.rho_day()[:, None] * self.a

    def corr(self):
        a, psi = self.a, self.psi
        m = a.shape[1]
        C = np.zeros((N_DAYS, m + 1, m + 1))
        C[:, 0, 0] = 1.0
        C[:, 0, 1:] = C[:, 1:, 0] = self.rho_day()[:, None] * a
        if self.kind == "gaussian":
            common = np.einsum("dmk,dlk->dml", self.B, self.B)
        else:
            common = self.b[:, :, None] * self.b[:, None, :] + np.einsum("dml,dql->dmq", self.Cg, self.Cg)
        C[:, 1:, 1:] = a[:, :, None] * a[:, None, :] + common + psi[:, :, None] * np.eye(m)[None]
        s = np.sqrt(np.einsum("dii->di", C))
        return C / (s[:, :, None] * s[:, None, :])


class Construction:
    def __init__(self, g, path=None, base=False):
        """g: the gauge; path: the construction file (default the committed one); base: allow a construction
        without its transition (a base being built, build.py), which gives one-time draws only."""
        z = np.load(path or os.path.join(DATA, f"{g}.npz"))
        meta = json.loads(str(z["meta"]))
        self.meta = meta
        self.g, self.kind, self.names, self.pers = meta["g"], meta["kind"], meta["names"], meta["persistence"]
        # the smoothing timescales (days) of the zero-state drivers in a basin with zero flow (G.5.3):
        # 'obs' for the observations (and N0), 'dry' for the drying models' drying noise and (unless 'dry_common'
        # gives its own) their common drying error;
        # 0 (absent): the state follows its latent driver itself, as first constructed
        self.zero_smooth = dict(meta.get("zero_smooth", {}))
        # drying models whose zeros censor their own score (the channel-loss form: zero when the model's own flow
        # is below its loss, Z_j < Phi^-1(p0_j)), not a separate drying state; their wet values come from their
        # wet-day distribution, as the observations' do
        self.zero_own = set(meta.get("zero_own", []))
        # the observations' fast part (weight w0 of their score, latent 'fast_obs'), followed by no member
        self.w0 = _w0_value(meta.get("fast_obs", 0.0))
        # Optional periodic lag-one transition of the fitted series' scores (30 Dec; SPARTA-type: Tsoukalas,
        # Efstratiadis and Makropoulos 2018): Z_t = A_d Z_t-1 + L_d e_t, with A_d the stored transition and
        # L_d L_d' = M0(d) - A_d M0(d-1) A_d' (valid by construction of A_d), so each day's joint law of the scores is
        # N(0, M0(d)), the same-day structure the answers use. Replaces the latents' persistence when present.
        if "transition_A" not in z.files and not base:
            raise ValueError(f"{g}: a construction needs its periodic lag-one transition (transition_A)")
        self.transition = z["transition_A"] if "transition_A" in z.files else None
        self._trans_L = None
        if np.any(np.asarray(self.w0) > 0):
            raise ValueError("a construction with a transition has no fast part")
        if self.kind != "gaussian":
            dry = [n for i, n in enumerate(meta["names"][1:], 1) if (z[f"p0_{i}"] > 0).any()]
            if self.zero_smooth.get("obs", 0) > 0 or any(n not in self.zero_own for n in dry):
                raise ValueError("a transition in the censored kind needs every zero state to censor its own score")
        self.fit = _Fit(z, self.kind, self.w0)
        self.m, self.s, self.pzero, self.shape = {}, {}, {}, {}
        for i, n in enumerate(self.names):
            self.m[n], self.s[n], self.pzero[n] = z[f"m_{i}"], z[f"s_{i}"], z[f"p0_{i}"]
            ends = np.cumsum(z[f"shape_len_{i}"])
            self.shape[n] = np.split(z[f"shape_{i}"], ends[:-1])
        self._maps = {}
        # the null formulations (R1, R2, N0; Appendix G, G.5.2 and G.5.3, on normal scores as the workplan
        # decided on 24 Dec), sized by build.nulls and stored with the construction
        self.nulls = None
        if "null_sigma" in z.files:
            self.nulls = dict(r1_member=str(z["null_r1_member"]), r2_members=[str(x) for x in z["null_r2_members"]],
                              sigma_r1=float(z["null_sigma"][0]), sigma_r2=float(z["null_sigma"][1]),
                              targets=z["null_targets"].tolist())
        self.series = self.names + (["R1", "R2", "N0"] if self.nulls else [])
        self.source = {"R1": self.nulls["r1_member"] if self.nulls else None, "R2": "QObs", "N0": "QObs"}
        for n in ("R1", "R2", "N0"):
            if self.nulls:
                self.pzero[n] = self.pzero["QObs"] if n == "N0" else np.zeros(N_DAYS)

    def stale(self):
        """Why the construction no longer matches the code that builds it (empty when it does): it records the
        fingerprint of that code when built (fingerprint.build_code_id); after a change the constructions must be
        rebuilt with build.py and committed again, so no result rests on a construction the current code would not
        give."""
        from validation.fully_synthetic.fingerprint import build_code_id
        rec, cur = self.meta.get("build_code"), build_code_id()
        if rec is None:
            return [f"{self.g}: no fingerprint of the fitting code is recorded"]
        if rec != cur:
            return [f"{self.g}: built with fitting code {rec}, the current fitting code is {cur}: rebuild the "
                    f"construction (python -m validation.fully_synthetic.build)"]
        return []

    def daymap(self, n, d):
        """The strictly increasing flow map of series n on day d (flowmap.DayMap). A null takes its source's map:
        R1 its member's, R2 and N0 the observations' (wet days)."""
        n = self.source.get(n) or n
        key = (n, int(d))
        if key not in self._maps:
            self._maps[key] = DayMap(self.m[n][d], self.s[n][d], self.shape[n][d])
        return self._maps[key]

    def day_corr(self):
        return self.fit.corr()

    def r2_weights(self):
        """Each day's weights of the members' scores in R2's mean, scaled to unit variance (the members' latent
        scores, wet ones in the intermittent basin)."""
        C = self.fit.corr()
        idx = [self.names.index(n) for n in self.nulls["r2_members"]]
        w = np.zeros((N_DAYS, len(self.names)))
        w[:, idx] = 1.0 / len(idx)
        v = np.einsum("di,dij,dj->d", w, C, w)
        return w / np.sqrt(v)[:, None]

    def day_corr_all(self):
        """Each day's correlation matrix of the scores of every series: the fitted ones, then R1, R2, N0."""
        C = self.fit.corr()
        p = C.shape[1]
        out = np.zeros((N_DAYS, p + 3, p + 3))
        out[:, :p, :p] = C
        i1 = self.names.index(self.nulls["r1_member"])
        k1, k2 = 1 / np.sqrt(1 + self.nulls["sigma_r1"] ** 2), 1 / np.sqrt(1 + self.nulls["sigma_r2"] ** 2)
        w = self.r2_weights()
        c1 = C[:, i1, :] * k1                                         # R1 with every fitted series
        c2 = np.einsum("dj,djk->dk", w, C) * k2                       # R2 with every fitted series
        out[:, p, :p] = out[:, :p, p] = c1
        out[:, p + 1, :p] = out[:, :p, p + 1] = c2
        out[:, p, p + 1] = out[:, p + 1, p] = c2[:, i1] * k1
        out[:, p, p] = out[:, p + 1, p + 1] = out[:, p + 2, p + 2] = 1.0
        return out

    def dry_score_mean(self):
        """(365, models): each drying model's expected score on its dry days, E[Z_j | dry] (zero for the others).
        Z_j and the drying variable W_j = a_j T + b_j F + s_j eta_j are jointly normal with correlation
        rho_j = (a_j^2 + b_j^2) / (sd_j sqrt(a_j^2 + b_j^2 + s_j^2)), and the model is dry when the standardized
        W_j is below c_j = Phi^-1(p_j), so E[Z_j | dry] = -rho_j phi(c_j) / Phi(c_j)."""
        out = np.zeros((N_DAYS, len(self.names) - 1))
        if self.kind == "gaussian":
            return out
        a, b, Cg, psi = self.fit._params()
        sdry = np.exp(self.fit.cs)
        sd = np.sqrt(a ** 2 + b ** 2 + np.sum(Cg ** 2, 2) + psi)
        a = self.fit.obs_loading()          # Z_j's covariance with W_j through the truth: a_j rho^2 a_j = (rho a_j)^2
        bd = self.fit.b_dry
        for j, n in enumerate(self.names[1:]):
            p0 = self.pzero[n]
            if not (p0 > 0).any():
                continue
            if n in self.zero_own:                       # the state is the score itself: E[Z | Z < c]
                c = stats.norm.ppf(np.clip(p0, 1e-12, 1 - 1e-12))
                out[:, j] = np.where(p0 > 0, -stats.norm.pdf(c) / np.maximum(stats.norm.cdf(c), 1e-300), 0.0)
                continue
            rF = smoothing(self.pers["common_1"], self.zero_smooth.get("dry_common", self.zero_smooth.get("dry", 0)))[0]
            rho = ((a[:, j] ** 2 + rF * b[:, j] * bd[:, j])
                   / (sd[:, j] * np.sqrt(a[:, j] ** 2 + bd[:, j] ** 2 + sdry[j] ** 2)))
            c = stats.norm.ppf(np.clip(p0, 1e-12, 1 - 1e-12))
            out[:, j] = np.where(p0 > 0, -rho * stats.norm.pdf(c) / np.maximum(stats.norm.cdf(c), 1e-300), 0.0)
        return out

    def shown_scores(self, day, Zall, wet):
        """The members' scores as their series show them: a dry model's score is replaced by its expected score
        given that it is dry (a function of what the model shows)."""
        Zs = Zall.copy()
        dm = self.dry_score_mean()
        for j in range(1, len(self.names)):
            Zs[:, j] = np.where(wet[:, j], Zall[:, j], dm[day, j - 1])
        return Zs

    def null_scores(self, day, Zall, e1, e2, wet=None):
        """R1's and R2's scores from the fitted series' scores Zall (observations first), their wet flags and the
        nulls' own noises. R2 averages the members' scores as shown (dry days: the expected score given dry), so it
        is a function of what the members show plus independent noise."""
        i1 = self.names.index(self.nulls["r1_member"])
        s1, s2 = self.nulls["sigma_r1"], self.nulls["sigma_r2"]
        z1 = (Zall[:, i1] + s1 * e1) / np.sqrt(1 + s1 ** 2)
        Zsh = Zall if wet is None else self.shown_scores(day, Zall, wet)
        z2 = (np.einsum("nj,nj->n", self.r2_weights()[day], Zsh) + s2 * e2) / np.sqrt(1 + s2 ** 2)
        return z1, z2

    def obs_parts(self):
        """The observations' score's AR(1) parts: the truth's with weight 1 - w0, the fast part's with weight w0."""
        if np.ndim(self.w0):
            raise ValueError("obs_parts needs a constant fast part (the intermittent kind)")
        parts = [((1 - self.w0) * w, p) for w, p in ar_parts(self.pers["truth"])]
        if self.w0 > 0:
            parts += [(self.w0 * w, p) for w, p in ar_parts(self.pers["fast_obs"])]
        return parts

    def obs_smoothing(self):
        """(r, sd) of the observations' smoothed score (smoothing)."""
        return smoothing(self.obs_parts(), self.zero_smooth.get("obs", 0))

    def obs_wet_cdf(self):
        """(t grid, G (365, grid)): G_d(t) = P(T <= t | wet) on day d when the observations are wet where their
        smoothed truth r T + sqrt(1 - r^2) U is at or above c_d = Phi^-1(p0_d). The wet value at T is the wet-day
        distribution's quantile at G_d(T), which gives the observations their wet-day distribution exactly."""
        if getattr(self, "_owc", None) is None:
            r, _ = self.obs_smoothing()
            t = np.linspace(-8.5, 8.5, 6801)
            G = np.zeros((N_DAYS, t.size))
            p0 = self.pzero["QObs"]
            for d in range(N_DAYS):
                if p0[d] <= 0:
                    G[d] = stats.norm.cdf(t)
                    continue
                c = stats.norm.ppf(p0[d])
                dens = stats.norm.pdf(t) * stats.norm.cdf((r * t - c) / math.sqrt(max(1 - r ** 2, 1e-12)))
                g = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(t))])
                G[d] = g / g[-1]
            self._owc = (t, G)
        return self._owc

    def obs_wet_prob(self, day, T):
        """G_d(T) for each (day, T)."""
        t, G = self.obs_wet_cdf()
        out = np.empty(np.size(T))
        T = np.asarray(T, float)
        for d in np.unique(day):
            sel = day == d
            out[sel] = np.interp(T[sel], t, G[d])
        return np.clip(out, 0.0, 1.0)

    def values(self, n, prob, sf, day):
        """Series n's analysis-scale value at probability prob (survival sf) on each day."""
        out = np.empty(prob.size)
        for d in np.unique(day):
            sel = day == d
            out[sel] = self.daymap(n, d).value(prob[sel], sf=sf[sel])
        return out

    def flows(self, day, Z, wet, names=None):
        """Flow = y^2 on wet days (y from the series' day map), zero when dry. In the intermittent basin the
        observations' (and N0's) wet probability is rescaled to their wet days; a model's wet value uses its own
        score. Perennial basins have no zeros (the data's rare model zeros, at most 0.05% of days, are not
        reproduced). names: the series of Z's columns (default the fitted ones)."""
        names = names or self.names
        out = np.zeros(Z.shape)
        for i, n in enumerate(names):
            p0 = self.pzero[n][day]
            P, Sf = stats.norm.cdf(Z[:, i]), stats.norm.sf(Z[:, i])
            if n in ("QObs", "N0") and self.kind != "gaussian" and self.zero_smooth.get("obs", 0) > 0:
                P = self.obs_wet_prob(day, Z[:, i]); Sf = 1 - P
            elif (n in ("QObs", "N0") or n in self.zero_own) and self.kind != "gaussian":
                pos = p0 > 0
                P = np.where(pos, (P - p0) / np.maximum(1 - p0, 1e-12), P)
                Sf = np.where(pos, Sf / np.maximum(1 - p0, 1e-12), Sf)
            P = np.clip(P, 0.0, 1.0)
            y = self.values(n, P, Sf, day)
            out[:, i] = np.where(wet[:, i], y ** 2, 0.0)
        return out


def calendar_day(idx):
    doy = idx.day_of_year.to_numpy() - 1
    return np.where(idx.is_leap_year & (doy >= 59), doy - 1, doy).astype(int)


def _scores_transition(con, day, rng, record):
    """_scores for a construction with a periodic lag-one transition (see Construction.transition)."""
    n = day.size
    M0 = con.fit.corr()[:, :len(con.names), :len(con.names)]
    m = M0.shape[1]
    if record:
        if con._trans_L is None:
            L = np.zeros_like(M0)
            for d in range(N_DAYS):
                S = M0[d] - con.transition[d] @ M0[(d - 1) % N_DAYS] @ con.transition[d].T
                ev, V = np.linalg.eigh((S + S.T) / 2)
                L[d] = V @ np.diag(np.sqrt(np.clip(ev, 0, None)))
            con._trans_L = L
        A_, L_ = con.transition, con._trans_L
        Zf = np.zeros((n, m))
        e = rng.standard_normal((n, m))
        Zf[0] = np.linalg.cholesky(M0[day[0]]) @ e[0]
        for t in range(1, n):
            if day[t] == day[t - 1]:               # 29 February shares 28 February's calendar day: the same law
                Zf[t] = Zf[t - 1]
            else:
                Zf[t] = A_[day[t]] @ Zf[t - 1] + L_[day[t]] @ e[t]
    else:                                                  # one-time draws: each day's law alone
        Zf = np.einsum("nij,nj->ni", np.linalg.cholesky(M0)[day], rng.standard_normal((n, m)))
    Zall = Zf
    wet = np.ones((n, m), bool)
    if con.kind != "gaussian":
        # zero flow where a series' own score is below its day's zero share (the parent-Gaussian form of
        # intermittency; Papalexiou 2018): the observations and every censoring model (zero_own), so each day's
        # zero states are functions of that day's scores alone, as answers.py and zero_answers.py require
        for j, nm in enumerate(con.names):
            p0 = con.pzero[nm][day]
            wet[:, j] = np.where(p0 > 0, Zf[:, j] >= stats.norm.ppf(np.clip(p0, 1e-12, 1 - 1e-12)), True)
    if not con.nulls:
        return Zall, wet
    # the nulls' noises and N0: the observations' own persistence, each day's score lag-1 autocorrelation
    # r_d = (A_d M0(d-1))[0, 0], as a periodic first-order autoregression with N(0, 1) margins (Thomas and Fiering)
    r = np.array([(con.transition[d] @ M0[(d - 1) % N_DAYS])[0, 0] for d in range(N_DAYS)])

    def ar(rr):
        x = rng.standard_normal(n)
        if record:
            for t in range(1, n):
                rd = rr[day[t]]
                x[t] = rd * x[t - 1] + math.sqrt(max(1 - rd * rd, 0.0)) * x[t]
        return x

    e1, e2, T0 = ar(r), ar(r), ar(r)
    z1, z2 = con.null_scores(day, Zall, e1, e2, None if con.kind == "gaussian" else wet)
    p0 = con.pzero["QObs"][day]
    wn = np.where(p0 > 0, T0 >= stats.norm.ppf(np.clip(p0, 1e-12, 1 - 1e-12)), True)
    return (np.column_stack([Zall, z1, z2, T0]),
            np.column_stack([wet, np.ones((n, 2), bool), wn]))


def _scores(con, day, rng, record=True):
    """Scores (observations first, then R1, R2, N0 when the construction has nulls) and wet flags on the given days:
    a record (record=True: the periodic lag-one transition through the days in order) or one-time draws (each day's
    law alone)."""
    if con.transition is None and (record or con.nulls):
        raise ValueError("a base without its transition gives one-time draws of the fitted series only")
    return _scores_transition(con, day, rng, record)


def realization(con: Construction, years: int, seed: int, persistence: float = 1.0):
    """`years` complete water years from 1 October 1980 (29 February shares 28 February's calendar day); flows of
    every series (con.series: the fitted ones, then R1, R2, N0 when the construction has them). persistence: the
    factor on every latent series' timescales (1: as fitted). It changes no answer, only how hard it is to reach."""
    if persistence != 1.0:
        # the periodic lag-one transition has no latent timescales to scale
        raise ValueError("a persistence factor is not defined for a construction with a periodic lag-one transition")
    dates = pd.date_range("1980-10-01", f"{1980 + years}-09-30", freq="D")
    day = calendar_day(dates)
    rng = np.random.default_rng(seed)
    Zs, wet = _scores(con, day, rng)
    return dates, con.flows(day, Zs, wet, names=con.series)


def one_time_draws(con: Construction, per_day: int, seed: int):
    """Independent draws of every series' flow on each calendar day (the one-time distribution, no persistence)."""
    day = np.repeat(np.arange(N_DAYS), per_day)
    rng = np.random.default_rng(seed)
    Zs, wet = _scores(con, day, rng, record=False)
    return day, Zs, wet, con.flows(day, Zs, wet, names=con.series)

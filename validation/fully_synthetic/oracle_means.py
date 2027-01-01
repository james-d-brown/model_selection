"""Known conditional means for the nonlinear tier's oracle run (Appendix G, C2 and C11).

FSOracle implements the interface of model_selection's NonlinearResidualTest.oracle for one realization of a frozen
construction: at each sample of a test, the true conditional distribution of the candidate (or the observations),
as the test sees it (the pipeline's standardized square root of flow, censored where the test's array is), given
the formulations in the conditioning set and the time of year, as nodes and weights. The core turns it into the
true conditional means of the feature map and of the variable itself (FeatureRowMap.expected).

What the test's arrays are is read from the arrays themselves: each conditioning column is matched to a series of
the realization at the test's rows (time positions are the record's rows), and the other columns must be the
seasonal phase. Anything that matches nothing is an error, so the oracle can never condition on the wrong thing.

Perennial basins (Gaussian kind): given the set's scores (each flow determines its score), the target's score is
normal with the day's conditional mean and variance (Construction.day_corr_all). Its value is integrated on
Gauss-Legendre nodes in probability, split where the value reaches the censoring threshold, so that the kink of
censoring falls on a node boundary.

The basin with zero flow (censored kind): the zero-flow engine's posterior of (T, Z_c, S) given what the set's
series show (zero_answers.ZeroBasin.condition, or condition_mix when R2 is involved), with the target's value
integrated on its kink nodes (the day map's plotting positions, the zero threshold and the censoring score), and a
drying candidate's dry atom. N0 and NU are independent of everything: given any set, each one's distribution is its
day's (NU's is its member's: nulls.py). R2 and RF (nulls.py) are the mean of their parents' flows times independent
gamma noise of mean one whose shape falls with that mean: given all their parents, each one's distribution is that
mean times the gamma law, exactly; they are only ever candidates (their fixed rounds), never conditioned on.

  oracle = FSOracle(con, dates, Q, mode="replace", extra={"NU": nu})   # Q: flows of con.series, as realization
                                                                        # returns; extra: NU's flows (nulls.py)
  run_pooled_analysis(data, cfg, censoring=..., oracle=oracle)
"""
from __future__ import annotations


import numpy as np
from scipy import stats


from validation.fully_synthetic.construction import calendar_day

_U, _UW = np.polynomial.legendre.leggauss(32)


class FSOracle:
    def __init__(self, con, dates, Q, mode="replace", width=0.1, extra=None, means=None):
        """extra: {"NU": flows}; means: {name: (flows, parents, parents' flows (n, k))} for R2 and RF (nulls.py)."""
        from model_selection.preprocessing.seasonal import seasonal_phase
        from model_selection.preprocessing.transforms import prepare_series
        if mode not in ("replace", "measure"):
            raise ValueError(mode)
        self.con, self.mode, self.width = con, mode, width
        self.day = calendar_day(dates)
        self.phase = seasonal_phase(dates)
        extra = dict(extra or {})
        if set(extra) - {"NU"}:
            raise ValueError(f"the oracle knows no extra series {sorted(set(extra) - {'NU'})}")
        means = dict(means or {})
        if set(means) - {"R2", "RF"}:
            raise ValueError(f"the oracle knows no mean-times-noise null {sorted(set(means) - {'R2', 'RF'})}")
        # R2 given here is the search's (nulls.py), which replaces the construction's normal-score R2
        self.names = [n for n in con.series if n not in means] + list(extra) + list(means)
        cols = {n: Q[:, i] for i, n in enumerate(con.series)}
        cols.update({n: np.asarray(v, float) for n, v in extra.items()})
        cols.update({n: np.asarray(v[0], float) for n, v in means.items()})
        # each mean-times-noise null: its parents and the mean it multiplies (nulls.mean_times_noise), with the
        # median positive mean that sets the noise's shape
        self.means = {}
        for n, (_, parents, pf) in means.items():
            level = np.asarray(pf, float).reshape(len(cols[n]), -1).mean(axis=1)
            pos = level[level > 0]
            self.means[n] = dict(parents=list(parents), level=level, med=float(np.median(pos)) if pos.size else 1.0)
        # the series independent of everything, with the series whose day distribution each one has
        self.indep = {"N0": "N0", **({"NU": con.nulls["r1_member"]} if "NU" in extra else {})}
        self.y = {n: np.sqrt(cols[n]) for n in self.names}          # analysis scale of the maps
        self.x = {n: prepare_series(cols[n]) for n in self.names}   # as the pipeline sees it
        self.affine = {}
        for n in self.names:                                                     # x = (y - a) / b, exactly
            b, a = np.polyfit(self.x[n], self.y[n], 1)
            if np.max(np.abs(a + b * self.x[n] - self.y[n])) > 1e-8 * max(1.0, np.max(self.y[n])):
                raise RuntimeError(f"{n}: the pipeline's transform is not affine in the square root of flow")
            self.affine[n] = (a, b)
        self.zero = con.kind != "gaussian"
        if not self.zero:
            self.C = con.day_corr_all()
        self._engines = {}
        self._cache = {}
        self.calls = 0

    # ------------------------------------------------------------------ what the test's arrays are
    def _which(self, values, rows):
        hits = [n for n in self.names if np.array_equal(values, self.x[n][rows])]
        if len(hits) != 1:
            hits = [n for n in self.names if np.allclose(values, self.x[n][rows], rtol=0, atol=1e-12)]
        if len(hits) != 1:
            raise ValueError(f"an array of the test matches {len(hits)} series of the realization")
        return hits[0]

    def _target(self, X, rows):
        from model_selection.preprocessing.censoring import censoring_record
        x = np.asarray(X, dtype=float).reshape(-1)
        rec = censoring_record(X)
        if rec is None:
            return self._which(x, rows), None
        unc, thr = rec
        name = self._which(np.asarray(unc, dtype=float).reshape(-1), rows)
        if not np.array_equal(np.maximum(self.x[name][rows], thr), x):
            raise ValueError(f"{name}: the censored array is not its record censored at its threshold")
        return name, float(thr)

    def _given(self, conditioning, rows):
        if conditioning is None:
            raise ValueError("the oracle needs the time of year in the conditioning set")
        Z = np.asarray(conditioning, dtype=float)
        Z = Z[:, None] if Z.ndim == 1 else Z
        names, season = [], 0
        ph = self.phase[rows]
        for j in range(Z.shape[1]):
            col = Z[:, j]
            if any(np.allclose(col, ph[:, k], rtol=0, atol=1e-12) for k in range(2)):
                season += 1
                continue
            names.append(self._which(col, rows))
        if season != 2:
            raise ValueError("the conditioning set must hold the seasonal phase (sin and cos)")
        return names

    # ------------------------------------------------------------------ the interface
    def conditional_distribution(self, X, conditioning, time_positions):
        rows = np.asarray(time_positions).astype(int)
        target, thr = self._target(X, rows)
        given = [n for n in self._given(conditioning, rows) if n not in self.indep]   # independent of everything
        if any(n in self.means for n in given):
            raise ValueError("a mean-times-noise null (R2, RF) is only ever a candidate, never conditioned on")
        if target in given:
            raise ValueError(f"{target} is both the target and in the conditioning set")
        key = (target, tuple(sorted(given)), thr, hash(rows.tobytes()), rows.size)
        if key in self._cache:                    # the backward pass and later rounds repeat sets
            return self._cache[key]
        self.calls += 1
        a, b = self.affine[target]
        ythr = None if thr is None else a + b * thr
        if target in self.indep:
            y, w = self._n0(rows, ythr, self.indep[target])
        elif target in self.means:
            y, w = self._mean_null(target, given, rows, ythr)
        elif self.zero:
            y, w = self._zero(target, given, rows, ythr)
        else:
            y, w = self._gauss(target, given, rows, ythr)
        out = ((y - a) / b, w)
        if len(self._cache) >= 64:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = out
        return out

    # ------------------------------------------------------------------ perennial basins
    def _score(self, n, rows):
        out = np.empty(rows.size)
        for d in np.unique(self.day[rows]):
            sel = self.day[rows] == d
            p = self.con.daymap(n, d).prob(self.y[n][rows][sel])
            out[sel] = stats.norm.ppf(np.clip(p, 1e-300, 1 - 1e-16))
        return out

    def _nodes_u(self, cut):
        """Gauss-Legendre nodes in probability on (0, cut) and (cut, 1), cut per sample (n,): (n, 64)."""
        cut = np.clip(cut, 0.0, 1.0)
        lo = 0.5 * cut[:, None] * (_U + 1)
        hi = cut[:, None] + 0.5 * (1 - cut)[:, None] * (_U + 1)
        return np.hstack([lo, hi]), np.hstack([0.5 * cut[:, None] * _UW, 0.5 * (1 - cut)[:, None] * _UW])

    def _gauss(self, target, given, rows, ythr):
        ser = list(self.con.series)                 # the order of day_corr_all's rows
        it = ser.index(target)
        ig = [ser.index(n) for n in given]
        S = np.column_stack([self._score(n, rows) for n in given]) if given else np.zeros((rows.size, 0))
        days = self.day[rows]
        Y = np.empty((rows.size, 2 * _U.size)); W = np.empty_like(Y)
        for d in np.unique(days):
            sel = days == d
            C = self.C[d]
            if ig:
                k = np.linalg.solve(C[np.ix_(ig, ig)], C[ig, it])
                mu, var = S[sel] @ k, C[it, it] - C[it, ig] @ k
            else:
                mu, var = np.zeros(sel.sum()), C[it, it]
            sd = np.sqrt(max(var, 1e-14))
            dm = self.con.daymap(target, d)
            if ythr is None:
                cut = np.full(sel.sum(), 0.5)
            else:                       # the probability at which the value reaches the threshold
                zthr = stats.norm.ppf(np.clip(dm.prob(np.array([ythr]))[0], 1e-300, 1 - 1e-16))
                cut = stats.norm.cdf((zthr - mu) / sd)
            u, wu = self._nodes_u(cut)
            s = mu[:, None] + sd * stats.norm.ppf(u)
            y = dm.value(stats.norm.cdf(s).ravel(), sf=stats.norm.sf(s).ravel()).reshape(s.shape)
            Y[sel] = y if ythr is None else np.maximum(y, ythr)
            W[sel] = wu
        return Y, W

    # ------------------------------------------------------------------ N0 (independent of everything)
    def _n0(self, rows, ythr, series="N0"):
        """The day distribution of a series independent of everything (N0: the observations'; NU: its member's): an
        atom at zero of the day's share of zero flow (none in a perennial basin), then the wet map on Gauss-Legendre
        nodes in probability."""
        days = self.day[rows]
        u, wu = self._nodes_u(np.full(1, 0.5))
        u, wu = u.ravel(), wu.ravel()
        Y = np.empty((rows.size, u.size + 1)); W = np.empty_like(Y)
        p0 = self.con.pzero[series]
        for d in np.unique(days):
            sel = days == d
            y = np.r_[0.0, self.con.daymap(series, d).value(u, sf=1 - u)]
            w = np.r_[p0[d], (1 - p0[d]) * wu]
            Y[sel] = (y if ythr is None else np.maximum(y, ythr))[None, :]
            W[sel] = w[None, :]
        return Y, W

    # ------------------------------------------------------------------ R2 and RF (the mean of their parents times noise)
    def _mean_null(self, target, given, rows, ythr):
        """Given all its parents, the null's value is sqrt(level * g), g gamma of mean one and shape
        k = 1.5 + 6.5 / (1 + level / median): nodes in probability split where the value reaches the censoring
        threshold. A day whose level is zero gives zero."""
        m = self.means[target]
        missing = [p for p in m["parents"] if p not in given]
        if missing:
            raise ValueError(f"{target}'s distribution is known only given all its parents; missing {missing}")
        level = m["level"][rows]
        k = 1.5 + 6.5 / (1.0 + level / m["med"])
        safe = np.where(level > 0, level, 1.0)
        if ythr is None:
            cut = np.full(rows.size, 0.5)
        else:
            cut = stats.gamma.cdf(ythr ** 2 / safe * k, k)
        u, wu = self._nodes_u(cut)
        g = stats.gamma.ppf(np.clip(u, 1e-15, 1 - 1e-15), k[:, None]) / k[:, None]
        y = np.sqrt(np.where(level[:, None] > 0, level[:, None] * g, 0.0))
        if ythr is not None:
            y = np.maximum(y, ythr)
        return y, wu

    # ------------------------------------------------------------------ the basin with zero flow
    def _engine(self, ythr_by_series):
        from validation.fully_synthetic.zero_answers import ZeroBasin
        key = tuple(sorted(ythr_by_series.items()))
        if key not in self._engines:
            zb = ZeroBasin(self.con, censored=False)
            if ythr_by_series:
                zb.censored = True
                zb.ytau = np.zeros(zb.m + 1)
                for i, y in ythr_by_series.items():
                    zb.ytau[i] = y
                    for d in range(365):
                        zb.zcut[d, i] = zb._score_at(i, d, y)
            self._engines[key] = zb
        return self._engines[key]

    def _zero(self, target, given, rows, ythr):
        zb0 = self._engine({})
        eng_names = zb0.names                                           # QObs, models, R1, R2
        it = eng_names.index(target)
        zb = self._engine({} if ythr is None else {it: ythr})
        members = [eng_names.index(n) - 1 for n in given]
        Y_rows, W_rows = [], []
        for r in rows:
            d = int(self.day[r])
            Zs = np.zeros(zb.m); wet = np.ones(zb.m, bool)
            for j in members:
                n = eng_names[j + 1]
                yv = self.y[n][r]
                wet[j] = yv > 0 or not zb.dries[j]
                if wet[j]:
                    p = self.con.daymap(n, d).prob(np.array([yv]))[0]
                    Zs[j] = stats.norm.ppf(np.clip(p, 1e-300, 1 - 1e-16))
            if target == "QObs":
                c = next((j for j in range(zb.m) if j not in members and not zb.dries[j]), None)
                if c is None:
                    c = next(j for j in range(zb.m) if j not in members)
            else:
                c = it - 1
            comps = (zb.condition_mix(d, members, c, Zs, wet) if zb.needs_mixture(c, members)
                     else [(0.0, zb.condition(d, members, c, Zs, wet))])
            y, w = self._zero_one(zb, comps, target == "QObs")
            Y_rows.append(y); W_rows.append(w)
        q = max(v.size for v in Y_rows)
        Y = np.zeros((rows.size, q)); W = np.zeros((rows.size, q))
        for i, (y, w) in enumerate(zip(Y_rows, W_rows)):
            Y[i, :y.size], W[i, :w.size] = y, w
            Y[i, y.size:] = y[-1]
        return Y, W

    def _zero_one(self, zb, comps, obs_target):
        """Nodes and weights of the target's value for one sample, from the engine's posterior components (as in
        ZeroBasin.moments and moments_mix)."""
        from validation.fully_synthetic.zero_answers import _phi2
        ks = [k for _, k in comps]
        lw = np.array([l for l, _ in comps]); amp = np.exp(lw - lw.max())
        (tlo, thi), (zlo, zhi) = zb._union(ks) if len(ks) > 1 else zb._ranges(ks[0])
        d, c = ks[0].d, ks[0].c
        if obs_target:
            tf, wtf = zb.fine(0, d, tlo, thi, width=self.width)
            w = np.zeros(tf.size)
            for ai, k in zip(amp, ks):
                Zn, wZ = zb._zcond(k, tf)
                Tn = np.broadcast_to(tf[:, None], Zn.shape)
                w += ai * (_phi2(Tn, Zn, k.m2, k.V2) * wtf[:, None] * wZ * zb._w0(k, Tn, Zn)).sum(1)
            return zb.g(0, d, tf), w / w.sum()
        zf, wzf = zb.fine(c + 1, d, zlo, zhi, width=self.width)
        wwet = np.zeros(zf.size); wdry = 0.0
        for ai, k in zip(amp, ks):
            Tc, wT = zb._tcond(k, zf)
            Zc = np.broadcast_to(zf[:, None], Tc.shape)
            Wz = _phi2(Tc, Zc, k.m2, k.V2) * wzf[:, None] * wT * zb._w0(k, Tc, Zc)
            pw = zb._pw(k, Tc, Zc) * np.ones_like(Wz)
            wwet += ai * (Wz * pw).sum(1)
            wdry += ai * float((Wz * (1 - pw)).sum())
        ydry = zb.ytau[c + 1] if zb.censored else 0.0
        y = np.r_[zb.g(c + 1, d, zf), ydry]
        w = np.r_[wwet, wdry]
        return y, w / w.sum()

"""C11's structures on the fully synthetic series (docs/methods.md, Appendix G, G.5.3 Structures for the search):
the semi-synthetic structures (validation.c11.structures) built from the generator's components instead of model
runs (FS). Every series is built on the analysis scale (the square root of flow); the pipeline receives its
signed square.

- The synthetic truth (generator.generate): T = max{0, m(d) + s(d) sum_j sqrt(w_j) U_j - L}, the components
  c_j = s(d) sqrt(w_j) U_j independent, the observations O = T w. In a basin with zero flow, m and s are the
  latent series' shift and scale and L is 0 (generator.fit_censored); in a perennial basin the floor at zero
  does not bind.
- A specialist: its own component c_j exactly, plus an independent copy of each other component (drawn with
  that component's distribution and persistence, so at the wrong times), on the latent series' shift and scale,
  floored at zero: it carries the truth's loss, so it is zero where its own total falls below the loss.
- A fractional member: a component plus an additive error s(d) sigma eps, eps a unit-variance Gaussian series
  with the components' dependence (generator.role_gaussian). sigma matches the member's correlation with its
  component (analysis scale, seasonal mean removed) to the semi-synthetic member's, given in `sizes`: the
  correlation of c_j with c_j + s sigma eps is sqrt(w_j / (w_j + sigma^2)) on every day, so
  sigma^2 = w_j (1 / rho^2 - 1) exactly.
- Shared errors: each specialist's own component plus one common additive error s(d) sigma_j eps, the same eps
  in every specialist, sigma_j matching that specialist's semi-synthetic correlation (as for the fractional
  members).
- The composite: the mean of the specialists' flows. The near-copy: the interflow specialist's flow times a
  lognormal error of mean one, log standard deviation from `sizes` (as the semi-synthetic near-copy), with the
  components' dependence. R1: one member times noise (the interflow specialist in the one-informative
  structure; elsewhere the first member in the order surface runoff, interflow, baseflow); R2: the members'
  mean times its own noise; each noise of mean one, gamma with shape 1.5 + 6.5 / (1 + y / y~), y the series it
  multiplies and y~ its median positive value, with the components' dependence.
- In place of the run on outside weather: an independent draw of the synthetic truth (shares only the season),
  "T0" in the fractional and shared-errors structures; the all-null structure is two such draws and the first
  times noise.

fs_structure(bt, dates, seed, name, step=0, sizes=None) -> (BasinData, answer), with the answer as in
validation.c11.structures. Only C11's structures are built here; the single-test cases are elsewhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import gamma as gamma_dist, norm

from validation.synthetic import generator as G

STRUCTURES = ("one_informative", "fractional", "composites", "near_copies", "shared_errors", "all_null")
COMPONENTS = ("fast", "inter", "base")
SPECIALIST = {"fast": "S_s", "inter": "S_i", "base": "S_b"}
FRACTIONAL = {"fast": "C_s", "inter": "C_i", "base": "C_b"}


def to_flow(a):
    """The flow the pipeline receives: the signed square of a series on the analysis scale."""
    return a * np.abs(a)


def to_analysis(q):
    return np.sign(q) * np.sqrt(np.abs(q))


class _Basin:
    """The basin type with every component in a role (generator.assign_roles), and one realization's season."""

    def __init__(self, bt, dates):
        self.bt = G.assign_roles(bt, next(c for c in COMPONENTS if c in bt.roles))
        self.role_of = {c: r for r, c in self.bt.role_comp.items() if c is not None}
        self.dates = dates
        self.m, self.s = G.seasonal(self.bt, dates)
        self.loss = G.basin_loss(self.bt)

    def components(self, rng):
        """{component: c_j} for an independent draw of every component (generator.parts, on the analysis scale)."""
        p = G.parts(self.bt, len(self.dates), rng)
        return {c: self.s * p[r] for c, r in self.role_of.items()}

    def total(self, comps):
        """A total flow on the analysis scale from components: the latent series floored at zero (the loss)."""
        return np.maximum(self.m + sum(comps.values()) - self.loss, 0.0)

    def gaussian(self, rng):
        """A unit-variance Gaussian series with the components' dependence (generator.role_gaussian)."""
        return G.role_gaussian(self.bt, len(self.dates), rng)

    def noise(self, rng, y):
        """Noise of mean one, gamma with shape 1.5 + 6.5 / (1 + y / y~), with the components' dependence."""
        pos = y[y > 0]
        rel = y / np.median(pos) if pos.size else np.ones_like(y)
        shape = 1.5 + 6.5 / (1.0 + np.maximum(rel, 0.0))
        u = np.clip(norm.cdf(self.gaussian(rng)), 1e-12, 1 - 1e-12)
        return gamma_dist.ppf(u, shape) / shape

    def lognormal(self, rng, log_sd):
        return np.exp(log_sd * self.gaussian(rng) - 0.5 * log_sd * log_sd)


def additive_sd(share: float, rho: float) -> float:
    """sigma such that corr(c, c + s sigma eps) = rho, for a component of variance share w: the correlation is
    sqrt(w / (w + sigma^2)) on every day, since both terms scale with s(d)."""
    if not 0 < rho <= 1:
        raise ValueError(f"correlation {rho} not in (0, 1]")
    return float(np.sqrt(share * (1.0 / rho ** 2 - 1.0)))


def fs_structure(bt, dates, seed, name, step=0, sizes=None):
    """(BasinData, answer) of one FS structure (module docstring). sizes: {"fractional_rho": {component: rho},
    "shared_rho": {component: rho}, "near_copy_sd": [log sd per step]} (the semi-synthetic counterparts)."""
    from model_selection.io.basin import BasinData
    if name not in STRUCTURES:
        raise ValueError(f"unknown structure {name!r}; one of {STRUCTURES}")
    sizes = sizes or {}
    rng = np.random.default_rng(seed)
    B = _Basin(bt, dates)
    comps = [c for c in COMPONENTS if c in B.role_of]
    true = B.components(rng)
    truth = B.total(true)
    sd = B.bt.obs_log_sd / 2.0                       # the measurement error on the analysis scale (generator)
    w = np.exp(sd * G.ar1(rng, len(dates), -1.0 / np.log(B.bt.obs_log_lag1)) - sd * sd / 2.0)
    obs = truth * w
    flows, ans = {}, {"members": [], "equivalent": [], "exchangeable": {}, "nulls": []}

    parts = {}

    def specialists(shared=None):
        out = {}
        for c in comps:
            own = true[c] + (0.0 if shared is None else shared[c])
            others = {k: v for k, v in B.components(rng).items() if k != c}   # its own independent copies
            out[c] = B.total({**others, c: own})
            parts[SPECIALIST[c]] = {"own": own, "others": others}
        return out

    if name == "one_informative":
        flows["S_i"] = to_flow(specialists()["inter"])
        ans["members"] = ["S_i"]
    elif name == "fractional":
        rho = sizes["fractional_rho"]
        for c in comps:
            sigma = additive_sd(B.bt.roles[c], rho[c])
            flows[FRACTIONAL[c]] = to_flow(true[c] + B.s * sigma * B.gaussian(rng))
        ans["members"] = [FRACTIONAL[c] for c in comps]
    else:
        shared = None
        if name == "shared_errors":
            eps = B.gaussian(rng)
            shared = {c: B.s * additive_sd(B.bt.roles[c], sizes["shared_rho"][c]) * eps for c in comps}
        if name != "all_null":
            spec = specialists(shared)
            flows.update({SPECIALIST[c]: to_flow(spec[c]) for c in comps})
            ans["members"] = [SPECIALIST[c] for c in comps]
        if name == "composites":
            mem = ans["members"]
            flows["B"] = sum(flows[m] for m in mem) / len(mem)
            ans["sources"] = {"B": mem}
            ans["equivalent"] = [mem] + [[("B" if y == x else y) for y in mem] for x in mem]
        if name == "near_copies":
            copy_sd = sizes["near_copy_sd"][step]
            flows["S_i_copy"] = flows["S_i"] * B.lognormal(rng, copy_sd)
            ans["sources"] = {"S_i_copy": "S_i"}
            ans["copy_sd"] = copy_sd
    members = [flows[m] for m in ans["members"]]
    if members:
        first = flows["S_i"] if name == "one_informative" else members[0]
        flows["R1"] = first * B.noise(rng, first)
        level = sum(members) / len(members)
        flows["R2"] = level * B.noise(rng, level)
        ans["nulls"] = ["R1", "R2"]
        if name in ("fractional", "shared_errors"):
            flows["T0"] = to_flow(B.total(B.components(rng)))      # an independent draw of the truth
            ans["nulls"].append("T0")
    else:                                                         # all null
        t0a, t0b = (to_flow(B.total(B.components(rng))) for _ in range(2))
        flows.update(T0a=t0a, T0b=t0b, R1=t0a * B.noise(rng, t0a))
        ans["nulls"] = ["T0a", "T0b", "R1"]
    gage = f"{B.bt.gauge}_fs_{name}_r{seed}"
    data = BasinData(gage=gage, formulations={k: pd.Series(v, index=dates) for k, v in flows.items()},
                     obs=pd.Series(to_flow(obs), index=dates))
    ans["_truth"], ans["_components"], ans["_parts"], ans["_season"] = truth, true, parts, (B.m, B.s, B.loss)
    return data, ans

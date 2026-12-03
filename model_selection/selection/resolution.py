"""
Formulations not selected, divided by a confidence bound on their
contribution (docs/methods.md, Interchangeable formulations, Classes and
Confidence bound in the linear tier).

When selection ends in the linear tier, the contribution of a formulation
not selected is its squared residual correlation with the observations,
rho^2, given the selected formulations and the seasonal terms: the quantity
the linear tier's acceptance test measures, on the residuals that test uses
(the tier's conditioning set, with the censored-mean regressors under
censoring; LinearResidualTest.run). The upper bound is the larger square of
the two ends of a confidence interval for rho:

    U = min(1, (|rho| + c s)^2),

s the standard error of rho from the resampled draws, c the simultaneous
critical value. The draws resample the correlation's influence terms,
psi_t = x_t y_t - rho (x_t^2 + y_t^2) / 2 on the standardized residuals,
whose mean's sampling variance is rho's to first order (the delta method;
tier_comparison.residual_correlation), with the acceptance test's dependent
wild bootstrap and HC2 scaling and its fixed-b reference (Shao, 2010; Kiefer
and Vogelsang, 2005), on the bandwidth the test's rule gives for these
residuals. The interval is simultaneous over the formulations not selected:
c is the (1 - alpha) quantile of the largest absolute standardized draw over
them, from shared multipliers (Westfall and Young, 1993). A formulation is
ruled out when U is below the acceptance floor: the equivalence test of
Schuirmann (1987), whose null hypothesis is a contribution at least the
floor, so a formulation whose contribution reaches the floor is ruled out
with probability at most alpha. Otherwise it is not resolvable.

The bound covers linear contributions only; nonlinear contributions are left
to the escalation tests of the stopping round, which test every remaining
candidate. The nonlinear tier's effect size is a lower bound by design, and
the free-form tier's information estimate has no established interval, so
formulations not selected in those tiers are not divided.

Cost: one least-squares fit per formulation not selected and one pass of the
multipliers, much less than one round of the linear test.
"""
from __future__ import annotations

import numpy as np

from model_selection.statistics.adequacy.tier_comparison import residual_correlation
from model_selection.statistics.conditional_independence.linear import (
    MULTIPLIER_CHUNK, _orthonormal_columns, augmented_conditioning,
)
from model_selection.statistics.conditional_independence.multipliers import dependent_wild_weights, fixed_b_draws
from model_selection.statistics.regression.linear import ols_fit
from model_selection.statistics.significance.block_length import DEFAULT_RUN_LENGTH, resolve_block
from model_selection.utils import as2d


def contribution_bounds(candidates: dict, obs, conditioning, *, floor: float, alpha: float, n_resamples: int,
                        rng: np.random.Generator, time_positions, dependence_lag: float,
                        grid_step: float | None = None, run_length: int = DEFAULT_RUN_LENGTH) -> dict:
    """The simultaneous upper confidence bound on the linear contribution of
    each candidate given `conditioning` (module docstring), for scalar
    candidates and observations.

    Returns {"bounds": {name: {"rho2", "upper_bound", "ruled_out"}},
    "critical_value", "level", "floor", "n_resamples", "dependence"}.
    Empty bounds when there are no candidates."""
    names = list(candidates)
    out = {"bounds": {}, "critical_value": None, "level": float(alpha), "floor": float(floor),
           "n_resamples": int(n_resamples), "dependence": None}
    if not names:
        return out
    n = as2d(obs).shape[0]
    resid, terms = {}, {}
    rho = {}
    for nm in names:
        if as2d(candidates[nm]).shape[1] != 1 or as2d(obs).shape[1] != 1:
            raise ValueError("the contribution bound is defined for one candidate and one observation column")
        z = augmented_conditioning(candidates[nm], obs, conditioning)
        _, r_o = ols_fit(obs, z)
        _, r_c = ols_fit(as2d(candidates[nm]), z)
        r_c, r_o = r_c[:, 0], r_o[:, 0]
        resid[nm] = (r_c, r_o)
        rho[nm], psi = residual_correlation(r_c, r_o)
        design = np.ones((n, 1)) if z is None else np.column_stack([np.ones(n), as2d(z)])
        leverage = np.sum(_orthonormal_columns(design) ** 2, axis=1)
        hc2 = 1.0 / np.sqrt(np.clip(1.0 - leverage, 1e-12, None))
        terms[nm] = (psi - psi.mean()) * hc2
    resolved = resolve_block(time_positions, dependence_lag, list(resid.values()), run_length, grid_step)
    T = np.column_stack([terms[nm] for nm in names])           # (n, k)
    draws = np.empty((n_resamples, len(names)))
    for start in range(0, n_resamples, MULTIPLIER_CHUNK):
        stop = min(start + MULTIPLIER_CHUNK, n_resamples)
        draws[start:stop] = dependent_wild_weights(time_positions, resolved.length, stop - start, rng) @ T / n
    q = fixed_b_draws(resolved.bandwidth_fraction, n_resamples, rng, n_steps=resolved.grid_length)
    draws /= np.sqrt(q)[:, None]
    se = np.sqrt(np.mean(draws ** 2, axis=0))
    standardized = np.abs(draws) / np.where(se > 0, se, 1.0)
    c = float(np.quantile(standardized.max(axis=1), 1.0 - alpha))
    for j, nm in enumerate(names):
        upper = float(min(1.0, (abs(rho[nm]) + c * se[j]) ** 2))
        out["bounds"][nm] = {"rho2": float(rho[nm] ** 2), "upper_bound": upper, "ruled_out": bool(upper < floor)}
    out.update(critical_value=c, dependence=resolved.to_record())
    return out


def bounds_apply(tier, sample) -> bool:
    """Whether formulations not selected in `tier` are divided by the bound
    (module docstring): the linear tier, on time steps (no clusters of
    events), with scalar candidates and observations."""
    if tier.name != "linear" or getattr(sample, "clusters", None) is not None:
        return False
    return as2d(sample.obs).shape[1] == 1 and all(as2d(v).shape[1] == 1 for v in sample.candidates.values())

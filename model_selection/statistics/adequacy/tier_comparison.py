"""
The linear tier's validity test for series of time steps: comparison with the
nonlinear tier (docs/methods.md, Linear tier).

Job. The linear tier's acceptance test is a generalised covariance measure
with least-squares regressions. Its numerator is a centred term plus a bias:
the mean product of the two regressions' errors, the parts of the
candidate's and the observations' conditional means on Z that a linear
regression misses (Shah and Peters, 2020). The test is valid when that bias
is small relative to the test's own standard error; a larger bias makes
false selections more likely. The validity test must therefore show, from
the data, that the bias is small enough for the false-selection rate to stay
within its tolerance, and otherwise lead to the nonlinear tier.

The bias. Where the linear regressions are adequate, the linear and the
nonlinear tier estimate the same residual association; where they miss a
shared curvature, the linear tier's residual association exceeds the
nonlinear tier's by that bias. The test estimates the bias as the difference
between the two tiers' residual associations on the correlation scale,

    D = corr(r_C, r_O) - corr(k_C, k_O),

with r the linear tier's own least-squares residuals (with the censored
series' fit-then-censor means as regressors) and k the nonlinear tier's own
residuals (each series less its conditional mean as that tier estimates it:
cross-fitted kernel ridge regression, fit-then-censor when censored), each
correlation scaled by its own tier's residual variances. This is
Hausman's (1978) comparison of an estimator efficient under the assumption
with one that is valid without it. The nonlinear tier's fit errors enter D
only through products of two fit errors, as in that tier's own test, so its
estimation error is of second order. The comparison uses the nonlinear tier's
machinery as that tier applies it: on records longer than the shared kernel
sample cap, on that many evenly spaced points (grid_subsample).

Its interval. A dependent wild bootstrap of the mean of the difference of the
two correlations' influence terms (residual_correlation; Shao, 2010), with the bandwidth set from the persistence of both tiers' residual
products, each draw divided by the square root of a draw of the fixed-b
variance functional (Kiefer and Vogelsang, 2005), as for the tiers' tests:
where the bandwidth spans a material share of the record, the variance
estimate is itself uncertain and on average too small.

The margin. The largest bias for which the acceptance test's probability of
a false selection stays within its tolerance. Under a bias b the residual
correlation is b plus the acceptance test's own sampling error, taken from
its undivided null draws (signed square roots of the squared correlations
that make its chance level); a false selection needs the test (the squared
correlation above the critical value of the null draws behind the p-value,
which in forward selection is the null of the maximum over the candidates)
and the floor (the squared correlation less the chance level at least the
effect-size floor). The acceptance test spends part of the false-selection
budget at zero bias, at its level; the tolerated bias spends the rest. With
the linear tier's level alpha / 2 and a tolerance of alpha, the
false-selection rate of the tier stays at alpha (selection.tiers).

The decision. Two one-sided tests (Schuirmann, 1987): the tier stays when the
upper bound of |D| at level alpha lies below the margin; otherwise, including
when the interval is too wide, the selection moves to the nonlinear tier
("not resolvable").
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from model_selection.statistics.adequacy.base import AdequacyTestOutcome
from model_selection.statistics.conditional_independence.multipliers import dependent_wild_weights, fixed_b_draws
from model_selection.statistics.significance.block_length import DEFAULT_RUN_LENGTH, resolve_block
from model_selection.statistics.significance.resampling import grid_subsample
from model_selection.utils import as2d


@dataclass(frozen=True)
class AcceptanceNull:
    """What the validity test needs of the acceptance test it protects.

    null : the draws the acceptance test's p-value is computed against (in
        forward selection the null of the maximum over the candidates); the
        observed squared correlation is significant when fewer than
        level * (len(null) + 1) - 1 of them are at least as large.
    width : the candidate's own undivided null draws of the squared
        correlation (JointTestResult.width_draws), whose mean is the chance
        level and whose signed square roots are the sampling error of the
        residual correlation.
    level : the acceptance test's level (the linear tier's, alpha / 2).
    tolerance : the largest false-selection rate allowed (alpha).
    effect_size_floor : the acceptance floor on the squared-correlation scale.
    period_starts : the water years' first time positions, for the nonlinear
        tier's cross-fitting blocks; None for blocks of equal span.
    """
    null: np.ndarray
    width: np.ndarray
    level: float
    tolerance: float
    effect_size_floor: float
    period_starts: np.ndarray | None = None


def acceptance_threshold(null: np.ndarray, width: np.ndarray, level: float, effect_size_floor: float) -> float:
    """The squared correlation a candidate must exceed to be accepted: the
    larger of the p-value's critical value (the largest value with at most K
    null draws at least as large, K + 1 < level (N + 1)) and the floor plus
    the chance level (the mean of the width draws). Infinite when no p-value
    below the level is attainable."""
    s = np.sort(np.asarray(null, dtype=float))[::-1]
    k = int(np.ceil(level * (s.size + 1) - 1.0)) - 1     # draws allowed at or above the observed value
    critical = np.inf if k < 0 else float(s[min(k, s.size - 1)])
    chance = min(float(np.mean(width)), 1.0) if np.size(width) else 0.0
    return max(critical, effect_size_floor + max(chance, 0.0))


def false_selection_rate(bias: np.ndarray | float, errors: np.ndarray, threshold: float) -> np.ndarray:
    """The share of the sampling errors e (both signs) for which the squared
    residual correlation (b + e)^2 exceeds the threshold, at each bias b."""
    b = np.atleast_1d(np.asarray(bias, dtype=float))
    a = np.abs(np.asarray(errors, dtype=float))
    c = np.sqrt(threshold)
    # The errors with both signs, sorted: |b + e| > c where e > c - b or e < -c - b.
    s = np.sort(np.concatenate([a, -a]))
    above = s.size - np.searchsorted(s, c - b, side="right")
    below = np.searchsorted(s, -c - b, side="left")
    return (above + below) / s.size


def size_margin(acceptance: AcceptanceNull) -> tuple[float, float]:
    """(margin, threshold): the largest bias b >= 0 up to which the
    false-selection rate (false_selection_rate) stays within the tolerance,
    and the acceptance threshold. The rate changes only where |b +- e| crosses
    the threshold's square root, so it is evaluated just past each such
    point; the margin is the first point past which it exceeds the
    tolerance (0 when it does so at no bias; infinite when nothing can be
    accepted)."""
    threshold = acceptance_threshold(acceptance.null, acceptance.width, acceptance.level,
                                     acceptance.effect_size_floor)
    if not np.isfinite(threshold):
        return np.inf, threshold
    errors = np.sqrt(np.clip(np.asarray(acceptance.width, dtype=float), 0.0, None))
    tol = acceptance.tolerance
    if false_selection_rate(0.0, errors, threshold)[0] > tol:
        return 0.0, threshold
    c = np.sqrt(threshold)
    points = np.unique(np.concatenate([c - errors, errors - c, c + errors]))
    points = points[points > 0]
    if points.size == 0:
        return np.inf, threshold
    step = 1e-12 * max(1.0, float(points.max()))
    over = np.flatnonzero(false_selection_rate(points + step, errors, threshold) > tol)
    return (float(points[over[0]]) if over.size else np.inf), threshold


def _subsample(values, idx):
    """values at rows idx; a censored series is censored again from its
    uncensored rows, so that the subsample carries its record."""
    from model_selection.preprocessing.censoring import censor_and_record, censoring_record, seasonal_record
    record = censoring_record(values)
    if record is None:
        return np.asarray(values)[idx]
    seasonal = seasonal_record(values)
    return censor_and_record(np.asarray(record[0])[idx], record[1], None if seasonal is None else seasonal[idx])


def nonlinear_tier_mean(values: np.ndarray, regression) -> np.ndarray:
    """The series' conditional mean as the nonlinear tier estimates it for a
    scalar series: location-scale fit on its uncensored values, pooled
    standardized residuals smeared, censored at the threshold when censored
    (regression.censored.censored_mean; the mean that
    censored_feature_means gives)."""
    from model_selection.preprocessing.censoring import censoring_record
    from model_selection.statistics.regression.censored import censored_mean
    record = censoring_record(values)
    if record is None:
        return censored_mean(np.asarray(values, dtype=float).ravel(), -np.inf, regression)
    return censored_mean(np.asarray(record[0], dtype=float).ravel(), record[1], regression)


def tier_comparison(candidate, obs, conditioning, time_positions, min_temporal_lag, grid_step,
                    rng: np.random.Generator, max_n: int, period_starts=None, nonlinear_conditioning=None) -> dict:
    """The two tiers' residuals on the comparison's sample (module docstring):
    {"r_c", "r_o", "k_c", "k_o", "time_positions", "grid_step", "idx"}.
    conditioning: the linear tier's conditioning set (with the first round's
    seasonal harmonics); nonlinear_conditioning: the nonlinear tier's, when it
    differs (the seasonal phase, which its kernel already treats flexibly)."""
    from model_selection.statistics.conditional_independence.linear import censored_mean_columns
    from model_selection.statistics.regression.kernel_residuals import shared_regression
    z = as2d(np.asarray(conditioning, dtype=float))
    n = z.shape[0]
    c = np.asarray(candidate, dtype=float).ravel()
    o = np.asarray(obs, dtype=float).ravel()
    # The linear tier's own residuals, on its whole sample.
    m = censored_mean_columns(candidate, obs, z)
    design = np.column_stack([np.ones(n), z] + ([] if m is None else [m]))
    U, sv, _ = np.linalg.svd(design, full_matrices=False)
    Q = U[:, sv > sv[0] * max(design.shape) * np.finfo(float).eps]
    r_c, r_o = c - Q @ (Q.T @ c), o - Q @ (Q.T @ o)
    # The nonlinear tier's own residuals, on its sample.
    t = np.asarray(time_positions)
    idx = np.arange(n)
    if grid_step is not None and n > max_n:
        idx, t, grid_step, _ = grid_subsample(t, grid_step, min_temporal_lag, max_n, rng, at_lag_spacing=False)
    z_nl = z if nonlinear_conditioning is None else as2d(np.asarray(nonlinear_conditioning, dtype=float))
    cs, os_, zs = _subsample(candidate, idx), _subsample(obs, idx), z_nl[idx]
    reg = shared_regression(zs, t, buffer=min_temporal_lag, period_starts=period_starts)
    k_c = np.asarray(cs, dtype=float).ravel() - nonlinear_tier_mean(cs, reg)
    k_o = np.asarray(os_, dtype=float).ravel() - nonlinear_tier_mean(os_, reg)
    return {"r_c": r_c[idx], "r_o": r_o[idx], "k_c": k_c - k_c.mean(), "k_o": k_o - k_o.mean(),
            "time_positions": t, "grid_step": grid_step, "idx": idx}


def residual_correlation(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """(rho, psi): the correlation of two mean-zero residual series, each
    scaled by its own root mean square, and its influence terms psi_i =
    x_i y_i - rho (x_i^2 + y_i^2) / 2 on the standardized series, whose mean
    is zero and whose mean's sampling variance is rho's to first order (the
    delta method). Each tier's residual correlation is scaled by that tier's
    own residual variances, so that both tiers estimate the same parameter
    (Hausman, 1978). (0, zeros) when either series is constant."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sx, sy = float(np.sqrt(np.mean(x ** 2))), float(np.sqrt(np.mean(y ** 2)))
    if sx <= 0 or sy <= 0:
        return 0.0, np.zeros(x.size)
    xs, ys = x / sx, y / sy
    rho = float(np.mean(xs * ys))
    return rho, xs * ys - rho * (xs ** 2 + ys ** 2) / 2.0


def tier_comparison_test(
        candidate, obs, conditioning, *, acceptance: AcceptanceNull, alpha: float, n_permutations: int,
        rng: np.random.Generator, time_positions, min_temporal_lag: float, grid_step: float | None = None,
        run_length: int = DEFAULT_RUN_LENGTH, max_n: int = 2000, nonlinear_conditioning=None) -> AdequacyTestOutcome:
    """The linear tier's validity test for a scalar candidate and scalar
    observations (module docstring). alpha: the level of the two one-sided
    tests. Returns an AdequacyTestOutcome whose p_value is the equivalence
    test's (below alpha: the bias is shown to be within the margin, and the
    tier is kept) and whose details hold the estimate, its bound, the margin
    and the acceptance threshold."""
    if as2d(candidate).shape[1] != 1 or as2d(obs).shape[1] != 1:
        raise ValueError("the comparison with the nonlinear tier is defined for one candidate and one "
                         "observation column")
    margin, threshold = size_margin(acceptance)
    parts = tier_comparison(candidate, obs, conditioning, time_positions, min_temporal_lag, grid_step, rng,
                            max_n, acceptance.period_starts, nonlinear_conditioning)
    r_c, r_o, k_c, k_o = parts["r_c"], parts["r_o"], parts["k_c"], parts["k_o"]
    n = r_c.size
    rho_lin, psi_lin = residual_correlation(r_c, r_o)
    rho_nl, psi_nl = residual_correlation(k_c, k_o)
    estimate = rho_lin - rho_nl
    terms = psi_lin - psi_nl
    block = resolve_block(parts["time_positions"], min_temporal_lag, [(r_c, r_o), (k_c, k_o)], run_length,
                          parts["grid_step"])
    W = dependent_wild_weights(parts["time_positions"], block.length, n_permutations, rng)
    draws = (W @ (terms - terms.mean())) / n
    q = fixed_b_draws(block.bandwidth_fraction, n_permutations, rng, n_steps=block.grid_length)
    draws = draws / np.sqrt(q)
    distance = margin - abs(estimate)
    p_value = float((np.sum(draws >= distance) + 1) / (n_permutations + 1))
    adequate = bool(p_value < alpha)
    bound = abs(estimate) + float(np.quantile(draws, 1.0 - alpha))
    if adequate:
        reason = (f"not rejected: the linear tier's residual correlation differs from the nonlinear tier's by "
                  f"{estimate:+.4g} (upper bound {bound:.4g}), within the {margin:.4g} that keeps the "
                  f"false-selection rate within {acceptance.tolerance:g} (equivalence p={p_value:.4g})")
    elif margin == 0.0:
        reason = ("rejected: the acceptance test leaves no room for a bias within the false-selection tolerance, "
                  f"so the linear tier's residual correlation cannot be shown close enough to the nonlinear "
                  f"tier's (difference {estimate:+.4g})")
    elif abs(estimate) >= margin:
        reason = (f"rejected: the linear tier's residual correlation differs from the nonlinear tier's by "
                  f"{estimate:+.4g}, beyond the {margin:.4g} that keeps the false-selection rate within "
                  f"{acceptance.tolerance:g}: the selected formulations cannot be removed linearly")
    else:
        reason = (f"rejected (not resolvable): the difference between the linear and the nonlinear tier's "
                  f"residual correlations, {estimate:+.4g}, has an upper bound of {bound:.4g}, which does not "
                  f"show it within the {margin:.4g} that keeps the false-selection rate within "
                  f"{acceptance.tolerance:g} (equivalence p={p_value:.4g})")
    dependence = {**block.to_record(), "level": alpha}
    return AdequacyTestOutcome(
        tier_adequate=adequate, decision_reason=reason, p_value=p_value, effect_size=estimate,
        block_length=block.length, dependence=dependence, n_draws=int(n_permutations),
        details={"estimate": estimate, "bound": bound, "margin": float(margin),
                 "acceptance_threshold": float(threshold), "acceptance_level": float(acceptance.level),
                 "tolerance": float(acceptance.tolerance), "n_samples": int(n),
                 "bandwidth_fraction": block.bandwidth_fraction})

"""
The three tiers of the selection cascade, each pairing a conditional
independence test with the escalation tests of its assumptions and its
effect-size floor (see docs/methods.md, The three tiers).

  linear    : linear-regression residual test; the linear adjustment test
              (can the selected formulations and covariates be removed
              linearly? For series of time steps, the comparison of the
              tier's residual association with the nonlinear tier's against
              the bias its acceptance test can bear, with that test at
              alpha / 2; for high-flow events and several features, a kernel
              score test of each regression), the candidate linearity test
              (RESET for single series, a kernel score test for several
              features) and the candidate effect-modification test (below).
  nonlinear : nonlinear-regression residual test; the candidate
              effect-modification test (does the candidate's relationship
              with the observations vary across the states of the
              conditioning set? a kernel interaction test).
  cmi       : the free-form tier, conditional mutual information; no
              escalation test.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import numpy as np

from model_selection.selection.config import TIERS, AdequacyConfig, SelectionConfig
from model_selection.statistics.adequacy.base import AdequacyPlotFunc, AdequacyTestFunc
from model_selection.statistics.adequacy.linearity import (
    make_linearity_adequacy_test, make_multivariate_linearity_adequacy_test,
)
from model_selection.statistics.adequacy.specification import linear_specification_test
from model_selection.statistics.adequacy.state_independence import make_state_independence_adequacy_test
from model_selection.statistics.association.base import StructuralCheckFunc
from model_selection.statistics.association.canonical import partial_cca_structural_adequacy
from model_selection.statistics.conditional_independence import (
    CMITest, ConditionalIndependenceTest, LinearResidualTest, NonlinearResidualTest,
)
from model_selection.utils import as2d

if TYPE_CHECKING:
    from model_selection.preprocessing.censoring import CensoredSeries

AdequacyPlotFactory = Callable[[str, str], "Callable | None"]
"""(plot_kind, tier_name) -> plot function or None (see
visualization.adequacy.make_adequacy_plot_func for the kinds)."""


@dataclass
class AdequacyCheck:
    """One adequacy test of a tier, with its optional diagnostic plot.

    stage "removal": checks how the selected formulations were removed; it runs
        before the significance test and a rejection escalates the tier.
    stage "relationship": checks the form of the relationship between the
        candidate and the observations; it runs after the significance test,
        and a rejection escalates the tier only if the candidate was not
        accepted (docs/methods.md, Selection).
    """
    name: str
    test: AdequacyTestFunc
    plot: AdequacyPlotFunc | None = None
    needs_conditioning: bool = False
    stage: str = "removal"
    labels_columns: bool = False  # test accepts column_labels for its decision reason
    needs_acceptance: bool = False
    """The test takes the acceptance test it protects (acceptance=
    tier_comparison.AcceptanceNull) and the cross-fitting blocks' water years
    (period_starts): the linear tier's comparison with the nonlinear tier."""
    least_squares: bool = False
    """The test's own regressions on the conditioning set are the linear
    tier's least squares, so it takes the linear tier's conditioning set
    (linear_conditioning); kernel tests take the conditioning set itself."""


@dataclass
class SelectionSample:
    """The data one selection trial runs on.

    candidates : {formulation: (n,) or (n, d)}; obs : matching array;
    time_positions : original-time index of each row; dependence_lag : in
    the same time units; feature_names : names of the columns of each
    vector-valued series (e.g. PC1, PC2), used in reports;
    grid_step : step of the regular time grid the rows lie on, with missing
    grid points allowed (timestep samples); None for event samples;
    covariates : (n, m) observation-free variables that every test conditions
        on in addition to the selected formulations, from round 1 (the
        parameters of the event samples' shared registration); None for none.
    covariate_label : the covariates in words, for diagnostic pages.
    partialled_covariates : covariates already removed from every series by
        cross-fitted kernel ridge regression (partial_out_covariates); None
        otherwise. The linear adjustment test's interaction part and the
        relationship checks still use them.
    partialled_df : effective degrees of freedom of that removal, counted as
        conditioning variables in the power calculation.
    clusters : cluster label of each row when the rows are grouped into
        clusters of dependent samples (high-flow events; time_positions are
        then cluster coordinates, statistics.significance.clusters); None
        otherwise.
    conditioning : {formulation: values} a formulation takes when it is in
        the conditioning set, where they differ from its values as a
        candidate; None when they do not. With censoring at high flow the
        candidates are censored and the conditioning values are not
        (docs/methods.md, Censoring at high flow).
    censored : the candidates' uncensored values and censoring thresholds
        when the candidates and observations are censored
        (preprocessing.censoring.CensoredSeries), so that a subsample of the
        rows can be censored again with its uncensored values; None
        otherwise.
    thinned_from : the record this sample was thinned from, when a tier runs
        on a subsample of it (the pooled pathway's nonlinear and CMI tiers),
        so that the information lost by thinning can be measured; None
        otherwise.
    seasonal_harmonics : (n, 2 (K - 1)) the harmonics 2..K of the calendar
        day (preprocessing.seasonal.harmonics), which the linear tier's
        least-squares regressions add to the conditioning set when no
        formulation is in it (linear_conditioning); None for none.
    period_starts : the time positions at which each water year begins, for
        the cross-fitting blocks of the tests' regressions
        (statistics.regression.kernel_residuals.crossfit_blocks); None for
        blocks of equal span. They describe the time axis, not the rows, so a
        subsample of the rows keeps them unchanged.
    """
    candidates: dict[str, np.ndarray]
    obs: np.ndarray
    time_positions: np.ndarray
    dependence_lag: int
    feature_names: tuple[str, ...] | None = None
    grid_step: float | None = None
    covariates: np.ndarray | None = None
    covariate_label: str | None = None
    partialled_covariates: np.ndarray | None = None
    partialled_df: float = 0.0
    clusters: np.ndarray | None = None
    conditioning: dict[str, np.ndarray] | None = None
    censored: CensoredSeries | None = None
    thinned_from: "SelectionSample | None" = field(default=None, compare=False, repr=False)
    period_starts: np.ndarray | None = field(default=None, compare=False, repr=False)
    seasonal_harmonics: np.ndarray | None = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        if self.conditioning is not None and set(self.conditioning) != set(self.candidates):
            raise ValueError("conditioning must have the same formulations as candidates")
        if self.censored is not None and set(self.censored.uncensored) != set(self.candidates):
            raise ValueError("censored must have the same formulations as candidates")
        if self.censored is not None:
            # The nonlinear tier recognizes a censored series by its record
            # (preprocessing.censoring); without one it would regress the
            # censored values directly, so a missing record is an error.
            from model_selection.preprocessing.censoring import censoring_record
            missing = [k for k, v in self.candidates.items() if censoring_record(v) is None]
            if censoring_record(self.obs) is None:
                missing.append("observations")
            if missing:
                raise ValueError("censored series must be made by CensoredSeries (censored_candidates, "
                                 f"censored_obs) so that they carry their uncensored values: {missing}")

    @property
    def conditioning_series(self) -> dict[str, np.ndarray]:
        """The values each formulation takes in the conditioning set."""
        return self.candidates if self.conditioning is None else self.conditioning

    def subset(self, idx: np.ndarray, time_positions: np.ndarray, grid_step: float | None) -> "SelectionSample":
        """The sample at rows idx (a subsample of the record), with the given
        positions and grid step; every row-aligned field is subset alike."""
        from dataclasses import replace
        rows = lambda d: None if d is None else {k: v[idx] for k, v in d.items()}
        censored = None if self.censored is None else self.censored.subset(idx)
        candidates, obs = rows(self.candidates), self.obs[idx]
        if censored is not None:
            # Censored again from the uncensored rows (the same values), so
            # that the subsample's arrays carry their uncensored values too.
            candidates = censored.censored_candidates()
            if censored.obs_uncensored is not None:
                obs = censored.censored_obs()
        return replace(
            self, candidates=candidates, obs=obs, time_positions=time_positions,
            grid_step=grid_step, covariates=None if self.covariates is None else self.covariates[idx],
            partialled_covariates=None if self.partialled_covariates is None else self.partialled_covariates[idx],
            clusters=None if self.clusters is None else self.clusters[idx],
            seasonal_harmonics=None if self.seasonal_harmonics is None else self.seasonal_harmonics[idx],
            conditioning=rows(self.conditioning),
            censored=censored,
            thinned_from=self.thinned_from if self.thinned_from is not None else self)


def partial_out_covariates(sample: SelectionSample) -> SelectionSample:
    """The sample with its covariates removed from every series (each
    candidate and the observations) by the nonlinear tier's cross-fitted
    kernel ridge regression, with the dependence-lag buffer: the partially
    linear model (Robinson, 1988; Chernozhukov et al., 2018). The selected
    formulations are candidates, so they are residualized too. Used by the
    high-flow linear tier, so that the registration parameters' nonlinear
    effect on the event features is removed before its least-squares
    regressions (docs/methods.md, Linear tier). The sample's
    own covariates are returned unchanged when there are none."""
    if sample.covariates is None or np.asarray(sample.covariates).size == 0:
        return sample
    if sample.conditioning is not None or sample.censored is not None:
        raise ValueError("partial_out_covariates does not support separate conditioning values or censoring")
    from dataclasses import replace
    from model_selection.statistics.regression.kernel_residuals import ConditioningRegression
    V = as2d(np.asarray(sample.covariates, dtype=float))
    reg = ConditioningRegression(V, sample.time_positions, buffer=sample.dependence_lag,
                                 period_starts=sample.period_starts)

    def resid(values):
        values = np.asarray(values, dtype=float)
        out = reg.residuals(as2d(values))[0]
        return out[:, 0] if values.ndim == 1 else out

    return replace(sample, candidates={k: resid(v) for k, v in sample.candidates.items()}, obs=resid(sample.obs),
                   covariates=None, partialled_covariates=V, partialled_df=reg.effective_df(as2d(sample.obs)))


@dataclass
class Tier:
    """A tier: its test, adequacy checks, effect-size floor on the test's own
    scale, optional structural check, and optionally its own sample (used to
    subsample long pooled records for the nonlinear tier)."""
    name: str
    test: ConditionalIndependenceTest
    effect_size_floor: float
    adequacy_checks: list[AdequacyCheck] = field(default_factory=list)
    adequacy_n_permutations: int = 200
    adequacy_alpha: float = 0.05
    adequacy_floor: float = 0.02
    adequacy_resampling_risk: float | None = None
    structural_check: StructuralCheckFunc | None = None
    sample: SelectionSample | None = None
    diagnostic_plots: list[AdequacyPlotFunc] = field(default_factory=list)
    level_share: float = 1.0
    """The share of alpha at which the tier's test decides (tier_level). The
    linear tier with its comparison with the nonlinear tier decides at
    LINEAR_LEVEL_SHARE of alpha; the rest of alpha is the false-selection
    rate its validity test tolerates from a bias (statistics.adequacy.
    tier_comparison)."""
    seasonal_harmonics: bool = False
    """The tier's least-squares regressions take the sample's seasonal
    harmonics when no formulation is in the conditioning set
    (linear_conditioning): the linear tier on series of time steps."""


def linear_conditioning(tier: Tier, sample: SelectionSample, z, names) -> np.ndarray | None:
    """The conditioning set of the tier's least-squares regressions given
    the formulations `names`: z (the covariates and those formulations), with
    the sample's seasonal harmonics added when the tier takes them and no
    formulation is in it. In the first round the time of year is the whole
    conditioning set, and the harmonics describe its shape beyond the sine and
    cosine; from the second round the selected formulations carry the
    seasonal shape (docs/methods.md, Seasonality)."""
    H = sample.seasonal_harmonics
    if not tier.seasonal_harmonics or names or H is None or np.size(H) == 0:
        return z
    return H if z is None else np.hstack([as2d(z), as2d(H)])


LINEAR_LEVEL_SHARE = 0.5
"""The linear tier's share of alpha when its validity test is the comparison
with the nonlinear tier: the acceptance test at alpha / 2, and a tolerated
bias that brings the false-selection rate to at most alpha. An equal split, a
convention (docs/methods.md, Linear tier)."""


def tier_level(tier: Tier, alpha: float) -> float:
    """The level at which the tier's test decides: alpha times its share."""
    return alpha * tier.level_share


def acceptance_null(tier: Tier, candidate, obs, conditioning, n_permutations: int, rng: np.random.Generator,
                    time_positions, dependence_lag, grid_step=None, alpha: float = 0.05, period_starts=None):
    """The acceptance test of one candidate on its own (no other candidates),
    at the tier's level and resamples, as its validity test needs it
    (statistics.adequacy.tier_comparison.AcceptanceNull): for callers that
    run the validity test outside selection (diagnostics)."""
    from model_selection.statistics.adequacy.tier_comparison import AcceptanceNull
    res = tier.test.run({"candidate": candidate}, obs, conditioning, tier_resamples(tier, n_permutations, alpha),
                        rng, time_positions, dependence_lag, grid_step=grid_step, period_starts=period_starts)
    return AcceptanceNull(res.null[:, 0], res.width_draws(0), tier_level(tier, alpha), alpha, tier.effect_size_floor,
                          period_starts)


def tier_resamples(tier: Tier, n_permutations: int, alpha: float) -> int:
    """Resamples of the tier's test: n_permutations at alpha; at a level l
    below alpha, as many as keep the Monte Carlo standard error of the
    p-value at the level the same share of the level, n alpha (1 - l) /
    (l (1 - alpha)) (significance.base.resamples_for_relative_error): 3,900
    for 1,900 at alpha / 2."""
    level = tier_level(tier, alpha)
    if level >= alpha:
        return int(n_permutations)
    return int(np.ceil(n_permutations * alpha * (1.0 - level) / (level * (1.0 - alpha)) - 1e-9))


def effect_size_floor_for_tier(effect_size_floor: float, tier: str) -> float:
    """Convert the R^2-like floor to a tier's scale. The linear tier's effect
    (one minus Wilks' lambda) and the nonlinear tier's cross-fitted magnitude
    are on the floor's scale; for CMI the floor becomes nats via
    I = -0.5 ln(1 - R^2), exact for Gaussian variables (Linfoot, 1957;
    docs/methods.md, p-values and effect sizes)."""
    if tier in ("linear", "nonlinear"):
        return effect_size_floor
    if tier == "cmi":
        return float(-0.5 * np.log(1.0 - effect_size_floor))
    raise ValueError(f"tier must be one of {TIERS} -- got {tier!r}")


def _effect_modification_check(a: AdequacyConfig, floor: float, run_length: int, plot, max_n: int) -> AdequacyCheck:
    """The candidate effect-modification test (linear and nonlinear tiers):
    does the candidate's relationship with the observations vary with the
    selected formulations' state? Both tiers' statistics average over states,
    so an interaction whose direction changes across states can cancel them.
    max_n is the shared kernel sample cap (SelectionConfig.nonlinear_max_n)."""
    return AdequacyCheck(
        "effect modification by the selected formulations",
        make_state_independence_adequacy_test(alpha=a.alpha, effect_size_floor=floor, ridge_lambda=a.ridge_lambda,
                                              max_n=max_n, run_length=run_length),
        plot, needs_conditioning=True, stage="relationship")


def _specification_check(a: AdequacyConfig, floor: float, run_length: int, max_n: int) -> AdequacyTestFunc:
    def _check(candidate, obs, conditioning, n_permutations=100, rng=None, time_positions=None,
               min_temporal_lag=0, column_labels=None, grid_step=None, interaction_with=None,
               resampling_risk=None):
        from model_selection.statistics.conditional_independence.linear import censored_mean_columns
        extra = censored_mean_columns(candidate, obs, conditioning)
        columns = np.column_stack([as2d(candidate), as2d(obs)])
        return linear_specification_test(
            columns, conditioning, a.alpha, floor, n_permutations,
            rng or np.random.default_rng(), time_positions if time_positions is not None else np.arange(len(columns)),
            min_temporal_lag, column_labels=column_labels, run_length=run_length, grid_step=grid_step,
            n_candidate_columns=as2d(candidate).shape[1], max_n=max_n,
            interaction_with=interaction_with, extra_regressors=extra, resampling_risk=resampling_risk,
        )
    return _check


def _comparison_check(a: AdequacyConfig, run_length: int, max_n: int) -> AdequacyTestFunc:
    """The linear tier's validity test for series of time steps: the
    comparison with the nonlinear tier, at the escalation tests' level
    (statistics.adequacy.tier_comparison). max_n is the shared kernel sample
    cap, on which the nonlinear tier's regression runs."""
    def _check(candidate, obs, conditioning, n_permutations=100, rng=None, time_positions=None,
               min_temporal_lag=0, grid_step=None, acceptance=None, period_starts=None, interaction_with=None,
               resampling_risk=None, nonlinear_conditioning=None):
        from dataclasses import replace
        from model_selection.statistics.adequacy.tier_comparison import tier_comparison_test
        if acceptance is None:
            raise ValueError("the comparison with the nonlinear tier needs the acceptance test it protects")
        if interaction_with is not None:
            raise ValueError("the comparison with the nonlinear tier is for series of time steps, which have no "
                             "covariates removed by kernel regression")
        if period_starts is not None:
            acceptance = replace(acceptance, period_starts=period_starts)
        return tier_comparison_test(
            candidate, obs, conditioning, acceptance=acceptance, alpha=a.alpha, n_permutations=n_permutations,
            rng=rng or np.random.default_rng(),
            time_positions=time_positions if time_positions is not None else np.arange(len(as2d(obs))),
            min_temporal_lag=min_temporal_lag, grid_step=grid_step, run_length=run_length, max_n=max_n,
            nonlinear_conditioning=nonlinear_conditioning)
    return _check


def _with_censored_means(check: AdequacyTestFunc) -> AdequacyTestFunc:
    """The check with the censored series' fit-then-censor means added to its
    conditioning set (conditional_independence.linear.augmented_conditioning),
    as in the linear tier's own regressions: for the candidate linearity
    test, whose regressions are least squares."""
    def _check(candidate, obs, conditioning, *args, **kwargs):
        from model_selection.statistics.conditional_independence.linear import augmented_conditioning
        return check(candidate, obs, augmented_conditioning(candidate, obs, conditioning), *args, **kwargs)
    return _check


def build_tier(
        name: str,
        selection: SelectionConfig,
        adequacy: AdequacyConfig | None = None,
        multivariate: bool = False,
        plot_factory: AdequacyPlotFactory | None = None,
        workers: int = -1,
        events: bool = False,
) -> Tier:
    """The tier `name`. Adequacy checks are attached only when `adequacy` is
    given (cascade mode); diagnostic plots, when plot_factory is given, are
    attached in every mode (docs/methods.md, Diagnostics). events: the samples
    are high-flow events (any number of feature columns), not a scalar time
    series; the nonlinear tier then takes every variable's feature means by
    regression, never by smearing a scalar series' residuals."""
    floor = effect_size_floor_for_tier(selection.effect_size_floor, name)
    a = adequacy
    plot = (lambda kind: plot_factory(kind, name)) if plot_factory else (lambda kind: None)
    adequacy_floor = a.resolved_effect_size_floor(selection) if a is not None else None
    run = selection.dependence_run_length
    cap = selection.nonlinear_max_n  # shared kernel sample cap
    if name == "linear":
        tier = Tier("linear", LinearResidualTest(run_length=run), floor,
                    structural_check=partial_cca_structural_adequacy)
        # Series of time steps: the first round's least-squares regressions take the seasonal harmonics.
        tier.seasonal_harmonics = not (multivariate or events)
        if a is not None:
            if multivariate:
                residual = make_multivariate_linearity_adequacy_test(
                    alpha=a.alpha, effect_size_floor=adequacy_floor, ridge_lambda=a.ridge_lambda, run_length=run)
                kind = "multivariate_linearity"
            else:
                residual = _with_censored_means(make_linearity_adequacy_test(
                    alpha=a.alpha, effect_size_floor=adequacy_floor, run_length=run))
                kind = "linearity"
            if multivariate or events:
                # Event features (several columns, covariates removed by kernel regression): the kernel score
                # test of each regression, with the intersection-union rule.
                validity = AdequacyCheck("nonlinear dependence on the selected formulations",
                                         _specification_check(a, a.resolved_adjustment_floor(selection), run, cap),
                                         plot("linear_specification"), needs_conditioning=True, stage="removal",
                                         labels_columns=True)
            else:
                # Series of time steps: the comparison with the nonlinear tier, which protects the acceptance
                # test at the tier's share of alpha (LINEAR_LEVEL_SHARE).
                validity = AdequacyCheck("nonlinear dependence on the selected formulations",
                                         _comparison_check(a, run, cap), plot("linear_specification"),
                                         needs_conditioning=True, stage="removal", needs_acceptance=True,
                                         least_squares=True)
                tier.level_share = LINEAR_LEVEL_SHARE
            tier.adequacy_checks = [
                validity,
                AdequacyCheck("nonlinear candidate-observation relation", residual, plot(kind),
                              stage="relationship", least_squares=not multivariate),
                _effect_modification_check(a, adequacy_floor, run, plot("state_independence"), cap),
            ]
        else:
            tier.diagnostic_plots = [p for p in (plot("linear_specification"),
                                                 plot("multivariate_linearity" if multivariate else "linearity"),
                                                 plot("state_independence"))
                                     if p is not None]
    elif name == "nonlinear":
        test = NonlinearResidualTest(run_length=run)
        if events:
            # The smear path is the pooled pathway's method for a scalar series; an event sample takes the
            # regression path whatever its number of components (NonlinearResidualTest.uncensored_feature_means).
            test.uncensored_feature_means = "regression"
        tier = Tier("nonlinear", test, floor)
        if a is not None:
            tier.adequacy_checks = [_effect_modification_check(a, adequacy_floor, run, plot("state_independence"), cap)]
        else:
            tier.diagnostic_plots = [p for p in (plot("state_independence"),) if p is not None]
    elif name == "cmi":
        tier = Tier("cmi", CMITest(k=selection.cmi_k,
                                   n_neighbors=selection.n_neighbors, workers=workers,
                                   run_length=run, theiler_window=selection.theiler_window), floor)
        if a is None:
            # without the cascade there is no rejected nonlinear trial to show
            # whether effect modification is present, so show it here
            tier.diagnostic_plots = [p for p in (plot("state_independence"),) if p is not None]
    else:
        raise ValueError(f"tier must be one of {TIERS} -- got {name!r}")
    if a is not None:
        tier.adequacy_n_permutations = a.resolved_n_permutations
        tier.adequacy_alpha = a.alpha
        tier.adequacy_floor = adequacy_floor
        tier.adequacy_resampling_risk = a.resampling_risk
    return tier


def build_cascade(
        selection: SelectionConfig,
        adequacy: AdequacyConfig,
        multivariate: bool,
        tier_samples: dict[str, SelectionSample] | None = None,
        plot_factory: AdequacyPlotFactory | None = None,
        workers: int = -1,
        events: bool = False,
) -> list[Tier]:
    """The linear, nonlinear and CMI tiers in cascade order. tier_samples maps
    a tier name to a sample replacing the trial sample for that tier (used to
    subsample long pooled records for the costlier tiers)."""
    tiers = [build_tier(name, selection, adequacy, multivariate, plot_factory, workers, events) for name in TIERS]
    for tier in tiers:
        tier.sample = (tier_samples or {}).get(tier.name)
    tiers[2].adequacy_checks = []
    return tiers

"""
Greedy forward selection of model formulations by conditional independence
testing (see docs/methods.md, The cascade).

Each round scores every remaining candidate with the tier's test given the
formulations selected so far, under one shared resampling. The candidate
with the largest effect size is the round's winner. In order:

  1. Structural check (linear tier): if the tier is undefined for the
     round's dimensions, the trial stops: as ill-posed in round 1, otherwise
     with the formulations already selected.
  2. Linear adjustment test (linear tier, whenever the conditioning set is
     non-empty, so from round 1 when covariates are conditioned on): can the
     selected formulations and covariates be removed linearly? For series of
     time steps it compares the linear tier's residual association with the
     nonlinear tier's, against the bias the winner's acceptance test can bear
     (statistics.adequacy.tier_comparison), and runs only when the winner
     would be accepted, since only an acceptance can be a false selection. If
     not, the trial is discarded (tier_rejected).
  3. Acceptance test: the winner's effect size is compared with the null
     distribution of the maximum effect size across all remaining
     candidates (Westfall and Young, 1993). Acceptance requires both conditions:
     p below the tier's level (alpha times its share, selection.tiers.
     tier_level), and the bias-corrected effect size (observed minus the mean
     of the winner's own null draws) reaching the effect-size floor.
  4. Candidate linearity and effect-modification tests (linear tier) or
     candidate effect-modification test (nonlinear tier): is the candidate
     related to the observations in the form the tier assumes? Recorded for
     information when the winner was accepted. When it was not, every
     remaining candidate is tested, the winner first, at alpha / (m k) for m
     remaining candidates and k tests (Bonferroni), each drawing resamples
     sequentially until its decision at that level is settled
     (docs/methods.md, Resamples per test), and the first rejection discards
     the trial so the cascade can escalate.

Selection stops at the first winner not accepted.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from model_selection.parallel import parallel_map
from model_selection.selection.tiers import SelectionSample, Tier, linear_conditioning, tier_level, tier_resamples
from model_selection.timing import elapsed_since, timed
from model_selection.statistics.power import effective_sample_size
from model_selection.statistics.conditional_independence import LinearResidualTest
from model_selection.statistics.significance.block_length import DEFAULT_RUN_LENGTH
from model_selection.statistics.significance.base import bias_correct_association, permutation_p_value
from model_selection.statistics.significance.clusters import consecutive_cluster_correlation
from model_selection.statistics.regression.linear import ols_fit
from model_selection.utils import as2d

THINNING_STREAM = 0x7417  # seed of the thinning measure's own null draws (_thinning_record)
logger = logging.getLogger(__name__)


def _with_effect_diagnostics(dependence: dict | None, test, candidate, effect_size_floor: float) -> dict | None:
    """The test's dependence record, with the regression diagnostics of the
    winner's effect size merged in (nonlinear tier): a short cross-fitting
    record, or a factor at the rank cap, in either regression counts. The
    low-rank approximation is material when the residual sums of squares may
    still change by a fraction eps with rank (rank_change): the effect size, one
    minus a ratio of them, may then move by about 2 eps, which is material
    when that reaches the effect-size floor. When the effect size's own
    factor reached the cap, its direction is also refitted at half the rank;
    a change of the floor or more is material. A capped feature factor is material whenever it occurs."""
    if dependence is None:
        return None
    out = dict(dependence)
    extra = getattr(test, "magnitude_diagnostics", {}).get(id(candidate))
    if extra:
        out["crossfit_blocks_short"] = bool(out.get("crossfit_blocks_short")) or extra["crossfit_blocks_short"]
        for key in ("low_rank_cap_share", "low_rank_rank_change", "effect_half_rank_change"):
            if key in extra:
                out[key] = max(float(out.get(key, 0.0)), extra[key])
    if "low_rank_rank_change" in out:
        out["low_rank_material"] = bool(2.0 * out["low_rank_rank_change"] >= effect_size_floor
                                        or out.get("effect_half_rank_change", 0.0) >= effect_size_floor
                                        or out.get("feature_factor_cap_share", 0.0) > 0)
    return out


@dataclass
class SelectionStep:
    """One tested winner.

    association is the winner's statistic on the tier's scale given the
    selection so far; effect is the effect size the acceptance test compared
    with the floor (the association minus its null mean in the linear and
    free-form tiers, the cross-fitted magnitude in the nonlinear tier); p_value is calibrated against the maximum across the
    n_candidates_tested candidates. diagnostics reports the test's assumption
    diagnostics (docs/methods.md, Diagnostics). effective_sample_size is the
    number of independent samples whose null matches the linear tier's
    resampled null on this step's sample (statistics.power; docs/methods.md,
    Effective sample size). block_length is the block length (or
    multiplier bandwidth) the significance test's resampling used, and
    dependence how it was obtained (docs/methods.md, Dependence between samples).
    thinning: when the tier ran on a subsample of the record, the effective
    sample size on the whole record and the share of the record's effective
    samples the subsample keeps (_thinning_record; docs/methods.md, Dependence
    between samples).
    """
    formulation: str
    association: float
    p_value: float
    accepted: bool
    n_selected_before: int
    n_candidates_tested: int
    dependence_lag: int
    null_mean: float = 0.0
    null_std: float = 0.0
    null_width_mean: float | None = None
    """Mean of the winner's width draws (JointTestResult.width_draws), from
    which the linear tier's chance level is computed; null_mean is that of
    the draws behind the p-value, which differ by the fixed-b division."""
    effect: float = 0.0
    magnitude_unsubstantiated: bool = False
    diagnostics: dict = field(default_factory=dict)
    adequacy: list[dict] = field(default_factory=list)
    other_candidates_checked: list[dict] = field(default_factory=list)
    tier: str | None = None
    """The tier whose test made this step (earlier tiers' accepted steps carry over after a
    power-only escalation)."""
    samples_per_dimension: float = float("inf")
    low_samples_per_dimension: bool = False
    effective_sample_size: float | None = None
    outcome: str | None = None
    """What the step shows (step_outcome), set by the selection stage."""
    thinning: dict | None = None
    block_length: int | None = None
    dependence: dict | None = None
    level: float | None = None
    """The level the acceptance test decided at: alpha times the tier's share
    (selection.tiers.tier_level)."""
    round_candidates: list[dict] = field(default_factory=list)
    """Every candidate this round tested, for diagnostics: its statistic, its
    p-value against the null of the maximum, whether it was significant at the
    level, and its effect size where the round computed one (every candidate
    in round 1 and when none is significant; otherwise the significant ones).
    In a round that stops the selection, also each candidate's effective sample
    size. Recorded only: nothing here changes a decision or a draw."""


@dataclass
class SelectionResult:
    """Outcome of one greedy selection trial.

    unconditional_association holds every candidate's effect size given no
    selection (round 1). When tier_rejected or ill_posed is True the trial is
    invalid and `selected` is []. ill_posed is True only when round 1 fails the
    tier's sample-size requirement; a later round that fails it ends the trial
    with the formulations already selected, and ill_posed_reason records why.
    diagnostic_plot_paths lists the adequacy plots written.
    """
    selected: list[str] = field(default_factory=list)
    trajectory: list[SelectionStep] = field(default_factory=list)
    stopped_reason: str = ""
    unconditional_association: dict[str, float] = field(default_factory=dict)
    unconditional_effect: dict[str, float] = field(default_factory=dict)
    """Every candidate's effect size in round 1, given only the sample's
    covariates: the share of the observations' variation each formulation
    explains on its own, on the analysis scale."""
    tier_rejected: bool = False
    tier_rejection_reason: str | None = None
    diagnostic_plot_paths: list[str] = field(default_factory=list)
    ill_posed: bool = False
    ill_posed_reason: str | None = None
    untestable: bool = False
    """True when a round could not be tested because the sample has too few
    independent clusters of events for any p-value below alpha
    (statistics.significance.clusters); ill_posed_reason says why. The
    selection is then the formulations accepted before that round."""
    forward_selected: list[str] = field(default_factory=list)
    """The formulations forward selection accepted, in selection order. Set
    by the backward pass (selection.backward), which may remove some of
    them; `selected` is then the final set."""
    backward: list[dict] = field(default_factory=list)
    timings: list[dict] = field(default_factory=list)
    """Wall-clock seconds of each stage of the analysis (model_selection.timing)."""
    """One record per test of the backward pass (selection.backward); empty
    when it was not run."""
    equivalence: list[dict] = field(default_factory=list)
    equivalent_sets: list[dict] = field(default_factory=list)
    equivalent_sets_summary: str = ""
    classes: dict | None = None
    """The class of every formulation after selection: distinct, exchangeable,
    not selected (in the linear tier, ruled out or not resolvable) or not
    tested (selection.equivalence.formulation_classes; docs/methods.md,
    Interchangeable formulations). None when the comparisons were not run."""
    escalation_continues: bool = False
    """True when the trial was rejected by a power-only (relationship) test:
    its acceptances remain valid, `selected` keeps them, and the next tier
    continues from them rather than restarting."""
    escalation_test: dict | None = None
    """On a rejected trial, the test that rejected the tier: round,
    candidate, check, p-value, level and resampling diagnostics."""


STEP_OUTCOMES = {
    "selected": "a contribution was detected, and its estimated size is at least the acceptance floor",
    "detected_below_floor": "a contribution was detected, but its estimated size is below the acceptance floor",
    "not_detected": "no contribution was detected; this is not evidence that none exists",
}
"""The outcomes of a selection step (step_outcome), with their meaning
(docs/methods.md, Step outcomes and the meaningful-effect threshold)."""


def step_outcome(step: "SelectionStep", alpha: float) -> str:
    """What a step's test shows, from its decision alone (STEP_OUTCOMES): its
    acceptance, its p-value against the level its test decided at (the step's
    level; alpha for a step without one) and whether its estimated size
    reached the floor."""
    if step.accepted:
        return "selected"
    level = step.level if step.level is not None else alpha
    return "not_detected" if step.p_value >= level else "detected_below_floor"


def _stack_selected(candidate_series: dict, selected: list[str],
                    covariates: np.ndarray | None = None) -> np.ndarray | None:
    """The conditioning set: the sample's covariates and the selected
    formulations' values; None when both are empty."""
    parts = ([] if covariates is None else [as2d(covariates)]) + [as2d(candidate_series[s]) for s in selected]
    return np.hstack(parts) if parts else None


def _thinning_record(record: SelectionSample, selected: list[str], winner: str, n_eff: float, n: int,
                     n_permutations: int, k_partialled: float, round_no: int, run_length: int) -> dict:
    """The information a tier's subsample keeps of the whole record, for the
    step's winner: the effective sample size of the linear tier's test on the
    whole record, computed as for the step's own sample (statistics.power),
    and the share of the record's effective samples the subsample keeps
    (docs/methods.md, Dependence between samples). The record's null draws
    come from a fixed random stream of their own, so the selection's draws are
    unchanged."""
    z_full = _stack_selected(record.conditioning_series, selected, record.covariates)
    values, obs = record.candidates[winner], record.obs
    k_y, k_x = as2d(obs).shape[1], as2d(values).shape[1]
    k_c = (0 if z_full is None else z_full.shape[1]) + k_partialled
    n_full = len(obs)
    t = record.time_positions if record.time_positions is not None else np.arange(n_full)
    stream = np.random.default_rng([THINNING_STREAM, round_no])
    full = LinearResidualTest(run_length=run_length).run(
        {winner: values}, obs, z_full, n_permutations, stream, t, record.dependence_lag, grid_step=record.grid_step)
    width = LinearResidualTest(run_length=run_length).unrestricted_width_draws(
        values, obs, z_full, n_permutations, stream, t, record.dependence_lag, grid_step=record.grid_step,
        test=full)
    n_eff_full = effective_sample_size(n_full, width, k_y, k_x, k_c)
    return {"n_samples": int(n), "n_samples_record": int(n_full), "effective_sample_size": float(n_eff),
            "effective_sample_size_record": float(n_eff_full),
            "information_retained": float(min(1.0, n_eff / n_eff_full)) if n_eff_full > 0 else None}


def _diagnostic_stream(rng: np.random.Generator, round_no: int) -> np.random.Generator:
    """A random stream for diagnostics that is independent of the selection's
    and leaves it untouched: rng.spawn would advance rng's count of children,
    and with it every later child's draws. Derived from rng's seed sequence
    with a spawn key that rng's own children do not reach."""
    seq = getattr(rng.bit_generator, "seed_seq", None)
    if not isinstance(seq, np.random.SeedSequence):
        return np.random.default_rng([2 ** 31 - 1, round_no])
    return np.random.default_rng(np.random.SeedSequence(entropy=seq.entropy,
                                                        spawn_key=tuple(seq.spawn_key) + (2 ** 31 - 1, round_no)))


def _candidates_record(result, effects, significant, null_max, n_eff=None) -> list[dict]:
    """SelectionStep.round_candidates for one round."""
    out = []
    for k, nm in enumerate(result.names):
        e = effects.get(nm)
        out.append({"formulation": nm, "statistic": float(result.observed[k]),
                    "p_value": float(permutation_p_value(float(result.observed[k]), null_max)),
                    "significant": nm in significant, "effect": None if e is None else float(e[0]),
                    "effective_sample_size": None if n_eff is None else n_eff.get(nm)})
    return out


def gate(observed: float, null_column: np.ndarray, null_max: np.ndarray, alpha: float,
         effect_size_floor: float, effect: float | None = None) -> tuple[bool, float, float]:
    """Apply both acceptance gates: the p-value of `observed` against the
    maximum null, and the effect size against the floor. The effect size is
    `effect` when given (the test's magnitude on the floor's scale),
    otherwise the observed value minus the mean of its own null draws.
    Returns (accepted, p_value, effect)."""
    p_value = permutation_p_value(observed, null_max)
    if effect is None:
        effect, _ = bias_correct_association(observed, null_column)
    accepted = bool(p_value < alpha and effect >= effect_size_floor)
    return accepted, float(p_value), float(effect)


def _column_labels(series: str, values: np.ndarray, feature_names: tuple[str, ...] | None) -> list[str]:
    """Readable names for the columns of one series, e.g.
    "candidate 'x', feature 2 (PC2)"; a single-column series is named alone."""
    d = as2d(values).shape[1]
    if d == 1 and not feature_names:
        return [series]
    names = list(feature_names) if feature_names and len(feature_names) == d else [None] * d
    return [f"{series}, feature {j + 1}" + (f" ({nm})" if nm else "") for j, nm in enumerate(names)]


def _sentence(reason: str) -> str:
    """A test's decision reason as a sentence."""
    reason = reason.strip()
    return (reason[:1].upper() + reason[1:] + ("" if reason.endswith(".") else ".")) if reason else ""


def greedy_forward_selection(
        sample: SelectionSample,
        tier: Tier,
        n_permutations: int = 500,
        alpha: float = 0.05,
        max_selected: int | None = None,
        rng: np.random.Generator | None = None,
        min_samples_per_dimension: float = 10.0,
        carried_steps: list[SelectionStep] | None = None,
        forced: list[str] | None = None,
        information_checks: bool = True,
) -> SelectionResult:
    """Run one greedy selection trial under `tier` on `sample`. Steps with
    fewer than min_samples_per_dimension samples per dimension (candidate,
    observations and selected set together) are flagged. carried_steps are
    accepted steps of an earlier tier that this trial continues from (after a
    power-only escalation): their formulations start the selection, and the
    steps start the trajectory. information_checks: run the relationship tests
    of an accepted winner, recorded for information only; False skips them,
    with the round's draws unchanged (their streams are still split off).

    forced: for the validation harness only (scripts/validation/run_part1,
    a selection fixed by a known-answer construction). Each round's winner is
    chosen among these formulations by the round's own rule (the largest
    effect among the significant ones, among all of them when none is), and
    is selected whatever the round decides; once all are selected, one more
    round runs as usual and nothing more is selected. When every round of an
    unforced trial would pick and accept these formulations, the trial is
    identical, draw for draw (scripts/validation/check_stage_identity)."""
    rng = rng or np.random.default_rng()
    candidates, obs = sample.candidates, sample.obs
    n = len(obs)
    # The tier's test decides at its share of alpha, with resamples for that level (selection.tiers.tier_level);
    # alpha itself is the false-selection rate its validity test keeps to.
    test_level = tier_level(tier, alpha)
    n_resamples = tier_resamples(tier, n_permutations, alpha)
    if sample.time_positions is not None and len(sample.time_positions) != n:
        raise ValueError(
            f"time_positions has length {len(sample.time_positions)} but obs has length {n}; "
            "they must index the same samples."
        )
    time_positions = sample.time_positions if sample.time_positions is not None else np.arange(n)
    lag = sample.dependence_lag

    carried_steps = list(carried_steps or [])
    selected: list[str] = [st.formulation for st in carried_steps]
    remaining = [c for c in candidates if c not in selected]
    trajectory: list[SelectionStep] = list(carried_steps)
    plots: list[str] = []
    unconditional: dict[str, float] = {}
    unconditional_effect: dict[str, float] = {}
    stopped_reason = "no candidates remaining"

    def finish(**kw) -> SelectionResult:
        return SelectionResult(selected=kw.pop("selected", selected), trajectory=trajectory,
                               stopped_reason=stopped_reason, unconditional_association=unconditional,
                               unconditional_effect=unconditional_effect,
                               diagnostic_plot_paths=plots, **kw)

    while remaining:
        if max_selected is not None and len(selected) >= max_selected:
            stopped_reason = f"reached max_selected={max_selected}"
            break
        z = _stack_selected(sample.conditioning_series, selected, sample.covariates)
        # The conditioning set of the tier's least-squares regressions: with the seasonal harmonics in the linear
        # tier's first round (selection.tiers.linear_conditioning); z itself otherwise and for kernel tests.
        z_test = linear_conditioning(tier, sample, z, selected)
        # With the covariates removed from every series (partial_out_covariates), the relationship checks and
        # their plots still condition on them, and the adjustment test's interaction part uses them.
        partialled = sample.partialled_covariates
        z_rel = z if partialled is None else (partialled if z is None else np.hstack([as2d(partialled), z]))
        k_partialled = sample.partialled_df
        round_no = len(selected) + 1

        if tier.structural_check is not None:
            k_dim = (0 if z_test is None else z_test.shape[1]) + int(np.ceil(k_partialled))
            d_c = max(as2d(candidates[c]).shape[1] for c in remaining)
            outcome = tier.structural_check(n, d_c, as2d(obs).shape[1], k_dim)
            if not outcome.well_posed:
                if not selected:
                    stopped_reason = f"ill-posed at round {round_no} (structural check): {outcome.reason}"
                    logger.info(f"[!] {stopped_reason}; trial discarded.")
                    return finish(selected=[], ill_posed=True, ill_posed_reason=outcome.reason)
                # The earlier rounds' tests met the requirement; only the next
                # test cannot be made, so selection ends with what it has.
                stopped_reason = (f"round {round_no} could not be tested (sample-size requirement): "
                                  f"{outcome.reason}; selection ends with the formulations already selected")
                logger.info(f"[!] {stopped_reason}.")
                return finish(ill_posed_reason=outcome.reason)

        logger.info(f"[*] Round {round_no} ({tier.name} tier): testing {len(remaining)} candidates "
                    f"with {n_resamples} resamples.")
        with timed(f"{tier.name} round {round_no}: significance test of {len(remaining)} candidates"):
            result = tier.test.run({c: candidates[c] for c in remaining}, obs, z_test, n_resamples, rng,
                                   time_positions, lag, grid_step=sample.grid_step, period_starts=sample.period_starts)
        smallest = (result.dependence or {}).get("smallest_p_value")
        if smallest is not None and smallest >= test_level:
            # Too few independent units (clusters of events) for the sign-flip
            # null to reach alpha (statistics.significance.clusters): no
            # candidate could be accepted, whatever the data.
            reason = (f"{(result.dependence or {}).get('n_blocks', 0):.0f} independent clusters of events: the "
                      f"smallest attainable p-value, {smallest:.3g}, is not below the level {test_level:g}")
            stopped_reason = (f"round {round_no} untestable: {reason}; selection ends with the formulations "
                              "already selected")
            logger.info(f"[!] {stopped_reason}.")
            if not selected:
                return finish(selected=[], ill_posed=True, ill_posed_reason=reason, untestable=True)
            return finish(ill_posed_reason=reason, untestable=True)
        if round_no == 1:
            unconditional = {nm: float(v) for nm, v in zip(result.names, result.observed)}
        # The round's winner is the candidate with the largest effect size among
        # those whose statistic is significant against the null of the maximum
        # (all candidates when none is). The maximum null controls false
        # selections for whichever candidate is chosen (Westfall and Young,
        # 1993), and a winner that is not accepted then means no remaining
        # candidate would be. In the linear and free-form tiers the effect size
        # is the statistic less the candidate's own chance level, so the winner
        # is usually, but not necessarily, the candidate with the largest
        # statistic; in the nonlinear tier it is a different quantity
        # (docs/methods.md, Acceptance test).
        null_max = result.null.max(axis=1)
        significant = [nm for k, nm in enumerate(result.names)
                       if permutation_p_value(float(result.observed[k]), null_max) < test_level]
        # Effect sizes are needed only for the candidates that can win: the
        # significant ones when there are any. Round 1 computes every
        # candidate's, for the report of each formulation on its own.
        ranked = result.names if (round_no == 1 or not significant) else significant
        pending = [nm for nm in (forced or []) if nm in result.names]
        if pending and not any(nm in significant for nm in pending):
            ranked = list(ranked) + [nm for nm in pending if nm not in ranked]

        def effect_of(nm):
            k = result.index(nm)
            return tier.test.magnitude(candidates[nm], obs, z_test, time_positions, lag, float(result.observed[k]),
                                       result.width_draws(k), grid_step=sample.grid_step,
                                       period_starts=sample.period_starts)
        with timed(f"{tier.name} round {round_no}: effect sizes of {len(ranked)} candidates"):
            if hasattr(tier.test, "magnitudes"):
                # The test pools the eigendecompositions of all these effect sizes (nonlinear tier).
                effects = tier.test.magnitudes({nm: candidates[nm] for nm in ranked}, obs, z_test, time_positions, lag,
                                               period_starts=sample.period_starts)
            else:
                effects = dict(zip(ranked, parallel_map(effect_of, ranked)))
        if round_no == 1:
            unconditional_effect = {nm: float(e[0]) for nm, e in effects.items()}
        pool = significant or result.names
        if pending:
            pool = [nm for nm in pool if nm in pending] or pending
        winner = max(pool, key=lambda nm: (effects[nm][0], nm))
        w = result.index(winner)
        winner_values = candidates[winner]
        # The acceptance test of the winner, as the linear tier's validity test needs it: the null of the maximum
        # its p-value is computed against, the winner's own undivided draws, the tier's level and the
        # false-selection tolerance alpha (statistics.adequacy.tier_comparison).
        from model_selection.statistics.adequacy.tier_comparison import AcceptanceNull
        acceptance = AcceptanceNull(null=null_max, width=result.width_draws(w), level=test_level, tolerance=alpha,
                                    effect_size_floor=tier.effect_size_floor)
        logger.info(f"[+] Round {round_no} winner: {winner} (effect size {effects[winner][0]:.4g}, "
                    f"statistic {result.observed[w]:.4g}).")

        round_label = (f"round{round_no}_{winner}_given_{'+'.join(selected)}" if selected
                       else f"round{round_no}_{winner}")
        def context(name: str, result: str | None = None):
            from model_selection.visualization.adequacy import PlotContext
            own = sample.covariates if sample.covariates is not None else partialled
            return PlotContext(tier=tier.name, round_no=round_no, candidate=name, selected=tuple(selected),
                               covariate_label=sample.covariate_label,
                               n_covariate_columns=0 if own is None else as2d(own).shape[1],
                               feature_names=sample.feature_names, result=result)

        def draw(check, name: str, result: str) -> None:
            if check.plot is not None:
                cond = z_rel if check.stage == "relationship" else z
                path = check.plot(candidates[name], obs, cond, round_label, context(name, result))
                if path is not None:
                    plots.append(path)

        # Descriptive plots first, so a round whose adequacy check rejects still has them.
        for plot in tier.diagnostic_plots:
            path = plot(winner_values, obs, z, round_label, context(winner))
            if path is not None:
                plots.append(path)

        def check_jobs(stage: str, names: list[str], level: float | None = None,
                       skip_acceptance: bool = False) -> list[tuple]:
            """(name, check, stream, level) for each of the stage's checks of
            each name. Each test draws from its own stream, split from the
            round's generator in this fixed order, so the tests are independent
            of each other, can run in parallel, and leave the round's own draws
            unchanged. level: the level the tests are made at, when below alpha
            (the escalation family); None for alpha. skip_acceptance: leave out
            the tests that protect an acceptance (needs_acceptance), when the
            winner is not accepted."""
            cond = z_rel if stage == "relationship" else z
            checks = [c for c in tier.adequacy_checks
                      if c.stage == stage and not (c.needs_conditioning and cond is None)
                      and not (skip_acceptance and c.needs_acceptance)]
            jobs = [(nm, c) for nm in names for c in checks]
            return [(nm, c, stream, level) for (nm, c), stream in zip(jobs, rng.spawn(len(jobs)))]

        def run_one(job) -> tuple:
            name, check, stream, level = job
            values = candidates[name]
            cond = z_rel if check.stage == "relationship" else z
            if check.least_squares:
                cond = linear_conditioning(tier, sample, cond, selected)
            extra = {}
            if check.stage == "removal":
                # The linear adjustment test divides alpha among its parts when it has several.
                extra["resampling_risk"] = tier.adequacy_resampling_risk
                if partialled is not None:
                    extra["interaction_with"] = partialled
                if check.needs_acceptance:
                    # The comparison with the nonlinear tier protects this round's acceptance test of the winner.
                    extra.update(acceptance=acceptance, period_starts=sample.period_starts, nonlinear_conditioning=z)
            if level is not None:
                extra.update(level=level, resampling_risk=tier.adequacy_resampling_risk)
            if check.labels_columns:
                extra["column_labels"] = (_column_labels(f"candidate '{name}'", values, sample.feature_names)
                                          + _column_labels("observations", obs, sample.feature_names))
            return check, check.test(values, obs, cond, n_permutations=tier.adequacy_n_permutations,
                                     rng=stream, time_positions=time_positions, min_temporal_lag=lag,
                                     grid_step=sample.grid_step, **extra)

        def run_checks(stage: str, name: str = winner, skip_acceptance: bool = False) -> list[tuple]:
            return parallel_map(run_one, check_jobs(stage, [name], skip_acceptance=skip_acceptance))

        def record(done: list[tuple], role: str) -> list[dict]:
            return [{"check": c.name, "adequate": o.tier_adequate, "role": role, "p_value": o.p_value,
                     "bias_corrected_semipartial_r2": o.bias_corrected_semipartial_effect_size,
                     "block_length": o.block_length, "dependence": o.dependence,
                     "n_resamples": o.n_draws, "settled": o.settled,
                     "decision_reason": o.decision_reason,
                     **({"details": o.details} if getattr(o, "details", None) is not None else {})} for c, o in done]

        null_column = result.null[:, w]
        effect, effect_null_mean = effects[winner]
        accepted, p_value, bias_corrected = gate(
            float(result.observed[w]), null_column, null_max, test_level, tier.effect_size_floor, effect=effect)
        decided = accepted
        if forced is not None:
            accepted = bool(pending)        # forced members are selected; after them, nothing more
        # Removal checks: can the selected formulations be removed by the tier? The
        # comparison with the nonlinear tier protects the acceptance against a false
        # selection, which only an acceptance can make, so it runs only when the winner
        # would be accepted; the kernel score test of events runs in every round.
        with timed(f"{tier.name} round {round_no}: validity test (linear adjustment)"):
            removal = run_checks("removal", skip_acceptance=not accepted)
        for check, outcome in removal:
            draw(check, winner, _sentence(outcome.decision_reason) + (
                f" The {tier.name} tier's results may then be invalid, so selection moves to the next tier, which "
                "starts a new trial from an empty selection." if not outcome.tier_adequate else
                f" The {tier.name} tier can be used for this round."))
        for check, outcome in removal:
            if not outcome.tier_adequate and not pending:
                stopped_reason = (f"tier rejected at round {round_no}: the check for "
                                  f"{check.name} rejects for '{winner}' ({outcome.decision_reason})")
                logger.info(f"[!] {stopped_reason}; trial discarded, escalation required.")
                return finish(selected=[], tier_rejected=True, tier_rejection_reason=outcome.decision_reason,
                              escalation_test={"round": round_no, "candidate": winner, "check": check.name,
                                               "p_value": outcome.p_value, "dependence": outcome.dependence})

        magnitude_unsubstantiated = bool(bias_corrected < tier.effect_size_floor)
        n_dims = (as2d(winner_values).shape[1] + as2d(obs).shape[1] + (0 if z_test is None else z_test.shape[1])
                  + k_partialled)
        samples_per_dimension = n / n_dims
        k_y, k_x = as2d(obs).shape[1], as2d(winner_values).shape[1]
        k_c = (0 if z_test is None else z_test.shape[1]) + k_partialled
        t_neff = time.perf_counter()
        if isinstance(tier.test, LinearResidualTest):
            linear_result = result
        else:
            # The linear tier's null on this step's sample, from an independent
            # random stream so the selection's own draws are unchanged.
            linear_result = LinearResidualTest(run_length=getattr(tier.test, "run_length", DEFAULT_RUN_LENGTH)).run(
                {winner: winner_values}, obs, z, n_permutations, rng.spawn(1)[0], time_positions, lag,
                grid_step=sample.grid_step)
        # The null's width, as a number of independent samples (statistics.power).
        # The width comes from the observations' unrestricted residuals, so that
        # the winner's own effect does not widen it
        # (LinearResidualTest.unrestricted_width_draws), at the linear test's bandwidth.
        width = LinearResidualTest(run_length=getattr(tier.test, "run_length", DEFAULT_RUN_LENGTH)
                                   ).unrestricted_width_draws(winner_values, obs, z_test, n_permutations, rng.spawn(1)[0],
                                                              time_positions, lag, grid_step=sample.grid_step,
                                                              test=linear_result)
        n_eff = effective_sample_size(n, width, k_y, k_x, k_c)
        elapsed_since(f"{tier.name} round {round_no}: effective sample size", t_neff)
        all_n_eff = None
        if not accepted:
            # The round stops the selection: the effective sample size of every candidate it tested, for
            # diagnostics, from a stream independent of the selection's (_diagnostic_stream).
            with timed(f"{tier.name} round {round_no}: effective sample sizes of the other candidates (diagnostic)"):
                diag = _diagnostic_stream(rng, round_no)
                lin = LinearResidualTest(run_length=getattr(tier.test, "run_length", DEFAULT_RUN_LENGTH))
                others = [nm for nm in result.names if nm != winner]
                all_n_eff = {winner: float(n_eff)}
                if others:
                    lin_all = result if isinstance(tier.test, LinearResidualTest) else lin.run(
                        {nm: candidates[nm] for nm in others}, obs, z, n_permutations, diag, time_positions, lag,
                        grid_step=sample.grid_step)
                    for nm in others:
                        w_nm = lin.unrestricted_width_draws(candidates[nm], obs, z_test, n_permutations, diag,
                                                            time_positions, lag, grid_step=sample.grid_step,
                                                            test=lin_all)
                        all_n_eff[nm] = float(effective_sample_size(n, w_nm, k_y, as2d(candidates[nm]).shape[1], k_c))
        thinning = (None if sample.thinned_from is None else
                    _thinning_record(sample.thinned_from, selected, winner, n_eff, n, n_permutations,
                                     k_partialled, round_no, getattr(tier.test, "run_length", DEFAULT_RUN_LENGTH)))
        trajectory.append(SelectionStep(
            formulation=winner, association=float(result.observed[w]), p_value=p_value, accepted=accepted, tier=tier.name,
            n_selected_before=len(selected), n_candidates_tested=len(remaining), dependence_lag=lag,
            block_length=result.block_length,
            dependence=_with_effect_diagnostics(result.dependence, tier.test, winner_values, tier.effect_size_floor),
            null_mean=float(np.mean(null_column)), null_std=float(np.std(null_column, ddof=1)),
            null_width_mean=float(np.mean(result.width_draws(w))),
            effect=bias_corrected,
            magnitude_unsubstantiated=magnitude_unsubstantiated,
            diagnostics={**result.diagnostics.get(winner, {}),
                         **({"effective_clusters": linear_result.diagnostics[winner]["effective_clusters"]}
                            if "effective_clusters" in linear_result.diagnostics.get(winner, {}) else {})},
            samples_per_dimension=samples_per_dimension,
            low_samples_per_dimension=bool(samples_per_dimension < min_samples_per_dimension),
            effective_sample_size=n_eff,
            thinning=thinning,
            level=test_level,
            round_candidates=_candidates_record(result, effects, significant, null_max, all_n_eff),
        ))
        if forced is not None:
            trajectory[-1].diagnostics["forced"] = {"forced": bool(pending), "accepted_by_test": bool(decided)}
        if sample.clusters is not None:
            # Do the terms of the statistic stay correlated across clusters treated as independent? The terms are
            # the products of the winner's and the observations' least-squares residuals on the conditioning set
            # (docs/methods.md, Dependence between samples).
            r_c, r_o = ols_fit(as2d(winner_values), z)[1], ols_fit(as2d(obs), z)[1]
            check = consecutive_cluster_correlation((r_c[:, :, None] * r_o[:, None, :]).reshape(n, -1),
                                                    time_positions, alpha)
            trajectory[-1].dependence = {**(trajectory[-1].dependence or {}),
                                         "cluster_terms_correlation": check["correlation"],
                                         "cluster_terms_standard_error": check["standard_error"],
                                         "n_clusters": check["n_clusters"],
                                         "cluster_terms_correlated": check["significant"]}
        logger.info(f"[+] {winner}: p={p_value:.4g}, effect {bias_corrected:.4g}, "
                    f"accepted={accepted}.")

        # Relationship checks come after the decision. If the winner was accepted,
        # they are recorded for information only: the tier has already detected
        # the contribution, and escalating could only lose power. If it was not
        # accepted, every remaining candidate is checked, since one whose
        # contribution is curved or changes sign with the state ranks low on
        # this tier's statistic: the tier's k relationship tests of the m
        # remaining candidates form one family, each at alpha / (m k)
        # (Bonferroni), and a departure in any of them escalates, so a
        # spurious escalation has probability at most alpha.
        step = trajectory[-1]
        if accepted and not information_checks:
            check_jobs("relationship", [winner])      # their streams, so that later draws are unchanged
            step.adequacy = record(removal, "decision")
        elif accepted:
            with timed(f"{tier.name} round {round_no}: power tests of the winner (information only)"):
                informative = run_checks("relationship")
            for check, outcome in informative:
                draw(check, winner, _sentence(outcome.decision_reason) + (
                    f" '{winner}' was accepted in this round, so this test is recorded for information only and "
                    "does not lead to the next tier."))
            step.adequacy = record(removal, "decision") + record(informative, "information")
        else:
            step.adequacy = record(removal, "decision")
            n_relationship = sum(c.stage == "relationship" and not (c.needs_conditioning and z_rel is None)
                                 for c in tier.adequacy_checks)
            level = tier.adequacy_alpha / (len(remaining) * max(n_relationship, 1))
            statistic = dict(zip(result.names, result.observed))
            family = [winner] + sorted((nm for nm in remaining if nm != winner),
                                       key=lambda nm: (-statistic.get(nm, 0.0), nm))
            # Every remaining candidate's tests run together, each with its own
            # stream; they are then read in order, best first, and reading stops
            # at the first departure, as if they had run one after another.
            jobs = check_jobs("relationship", family if n_relationship else [], level)
            with timed(f"{tier.name} round {round_no}: power tests of {len(family) if n_relationship else 0} "
                       "remaining candidates"):
                outcomes = parallel_map(run_one, jobs)
            checked_by = {}
            for (nm, _, _, _), done in zip(jobs, outcomes):
                checked_by.setdefault(nm, []).append(done)
            for nm in (family if n_relationship else []):
                departing = None
                for check, outcome in checked_by.get(nm, []):
                    # A test made below alpha decided at the level itself (tier_adequate); one
                    # made at alpha (a single remaining candidate and test) is read at the level.
                    departs = bool(not outcome.tier_adequate
                                   and (outcome.level == level or outcome.p_value < level))
                    if nm == winner:
                        draw(check, winner, (
                            f"p = {outcome.p_value:.3g}, tested at {level:.3g}: the level α = "
                            f"{tier.adequacy_alpha:g} divided among the {len(remaining)} remaining "
                            f"candidate{'s' if len(remaining) > 1 else ''} and the tier's {n_relationship} "
                            f"test{'s' if n_relationship > 1 else ''} (Bonferroni). "
                            + (f"'{winner}' departs, so selection continues in the next tier from the current "
                               "selection." if departs else
                               f"No departure for '{winner}'; another remaining candidate may still depart.")))
                        entry = record([(check, outcome)], "decision")[0]
                        entry.update(adequate=not departs, level=level)
                        step.adequacy.append(entry)
                    else:
                        step.other_candidates_checked.append({
                            "candidate": nm, "check": check.name, "p_value": outcome.p_value, "level": level,
                            "bias_corrected_semipartial_r2": outcome.bias_corrected_semipartial_effect_size,
                            "n_resamples": outcome.n_draws, "settled": outcome.settled,
                            "dependence": outcome.dependence, "departs": departs})
                    if departs and departing is None:
                        departing = (check, outcome)
                if departing is None:
                    continue
                check, outcome = departing
                whose = f"'{winner}'" if nm == winner else f"the remaining candidate '{nm}'"
                stopped_reason = (f"tier rejected at round {round_no}: '{winner}' not accepted under the "
                                  f"{tier.name} tier, and the check for {check.name} rejects for {whose} at "
                                  f"{level:.3g} (Bonferroni across {n_relationship} test(s) of each of the "
                                  f"{len(remaining)} remaining candidates; "
                                  f"{outcome.decision_reason})")
                logger.info(f"[!] {stopped_reason}; escalation required, continuing from the selection so far.")
                # A relationship test concerns power only: the acceptances so far remain valid, so the next tier
                # continues from them.
                return finish(selected=list(selected), tier_rejected=True, tier_rejection_reason=outcome.decision_reason,
                              escalation_continues=True,
                              escalation_test={"round": round_no, "candidate": nm, "check": check.name,
                                               "p_value": outcome.p_value, "level": level,
                                               "dependence": outcome.dependence})

        if not accepted:
            failed = []
            if magnitude_unsubstantiated:
                if effect_null_mean is None:
                    failed.append(f"magnitude unsubstantiated (effect {bias_corrected:.4g}, the cross-fitted share of "
                                  "the observations' remaining generalized variance, < effect_size_floor "
                                  f"{tier.effect_size_floor:.4g})")
                else:
                    failed.append(f"magnitude unsubstantiated (bias-corrected effect {bias_corrected:.4g} < "
                                  f"effect_size_floor {tier.effect_size_floor:.4g}; raw {result.observed[w]:.4g}, "
                                  f"null mean {effect_null_mean:.4g})")
            if p_value >= test_level:
                failed.append(f"not statistically significant (p={p_value:.4g} >= the level {test_level:.4g})")
            stopped_reason = f"'{winner}' not accepted: " + "; ".join(failed)
            if p_value < test_level:
                # Significant, but the point estimate of its size is below the floor.
                stopped_reason += (f". The contribution is statistically significant (p={p_value:.4g}), but its "
                                   "estimated size is below the effect-size floor")
            if forced is not None and decided:
                stopped_reason = f"the fixed selection is complete ('{winner}' would have been accepted)"
            break
        selected.append(winner)
        remaining.remove(winner)
    else:
        if selected:
            stopped_reason = "all candidates selected"

    logger.info("[+] Completed greedy forward selection")
    return finish()

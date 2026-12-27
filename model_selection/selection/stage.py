"""The selection stage shared by the pooled and high-flow event pathways: run one
tier or the cascade on a prepared sample."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from model_selection.selection.backward import backward_pass
from model_selection.selection.cascade import run_tiered_selection
from model_selection.selection.config import CASCADE, AdequacyConfig, SelectionConfig
from model_selection.selection.equivalence import (
    equally_supported_sets, formulation_classes, information_equivalence, summarize_sets,
)
from model_selection.selection.greedy import SelectionResult, greedy_forward_selection, step_outcome
from model_selection import timing
from model_selection.selection.tiers import AdequacyPlotFactory, SelectionSample, Tier, build_cascade, build_tier

logger = logging.getLogger(__name__)


@dataclass
class SelectionOutcome:
    """Result of the selection stage. tier is the tier that produced
    `selection` (the committed one in cascade mode), for follow-up tests that
    must use the same test; committed_tier and attempted_tiers are set only in
    cascade mode."""
    selection: SelectionResult
    tier: Tier
    committed_tier: str | None = None
    attempted_tiers: list[dict] = field(default_factory=list)


def between_levels_notes(selection, alpha: float) -> list[str]:
    """Notes naming each round winner that was not selected only because its
    tier tests below alpha: a p-value between the tier's level and alpha, with
    its effect at the floor (the linear tier tests at alpha / 2;
    selection.tiers.LINEAR_LEVEL_SHARE). It would have been selected at alpha.
    The notes change no decision."""
    notes = []
    for st in getattr(selection, "trajectory", []) or []:
        level = st.level if st.level is not None else alpha
        if (not st.accepted and level < alpha and level <= st.p_value < alpha
                and not st.magnitude_unsubstantiated):
            notes.append(f"'{st.formulation}' ({st.tier} tier, round {st.n_selected_before + 1}) was not selected: its "
                         f"p-value, {st.p_value:.3g}, lies between the tier's level {level:g} and alpha = {alpha:g}, "
                         f"with effect {st.effect:.3g}; it would have been selected at alpha.")
    return notes


def _set_oracle(tiers, oracle) -> None:
    """Give the nonlinear tier's acceptance test the oracle, if any. Only that
    test: the tier's escalation test and the linear tier's comparison with
    the nonlinear tier keep their own regressions."""
    if oracle is None:
        return
    for tier in tiers:
        if tier.name == "nonlinear":
            tier.test.oracle = oracle


def run_selection_stage(
        sample: SelectionSample,
        selection: SelectionConfig,
        adequacy: AdequacyConfig,
        multivariate: bool,
        rng: np.random.Generator,
        tier_samples: dict[str, SelectionSample] | None = None,
        plot_factory: AdequacyPlotFactory | None = None,
        label: str = "",
        events: bool = False,
        oracle=None,
) -> SelectionOutcome:
    """Select formulations from `sample` according to selection.measure.

    multivariate : samples are vectors (functional scores) rather than
        scalars; chooses the linear tier's residual-linearity test.
    tier_samples : per-tier replacement samples (subsampled long records).
    label : included in log messages.
    events : the samples are high-flow events (selection.tiers.build_tier).
    oracle : known conditional means for the nonlinear tier's acceptance test,
        in validation only (NonlinearResidualTest.oracle); None for the method.
    """
    from model_selection.parallel import set_workers
    from model_selection.statistics.regression.kernel_residuals import set_low_rank
    set_workers(selection.n_jobs)
    set_low_rank(selection.nonlinear_rank)
    if selection.measure == CASCADE:
        tiers = build_cascade(selection, adequacy, multivariate, tier_samples, plot_factory, events=events)
        _set_oracle(tiers, oracle)
        tiers = tiers[[t.name for t in tiers].index(selection.cascade_start):]     # a later start leaves out earlier tiers
        logger.info(f"[*] Tiered ({' -> '.join(t.name for t in tiers)}) forward selection ({label})")
        tiered = run_tiered_selection(sample, tiers, selection.resolved_n_permutations, selection.alpha, rng=rng,
                                      min_samples_per_dimension=selection.min_samples_per_dimension,
                                      information_checks=selection.information_checks)
        logger.info(f"[+] Completed tiered selection ({label}): committed tier {tiered.committed_tier}")
        committed = next(t for t in tiers if t.name == tiered.committed_tier)
        _assign_outcomes(tiered.selection, selection)
        contexts = {t.name: (t, t.sample or sample) for t in tiers}
        _shrink(tiered.selection, committed.sample or sample, committed, selection, rng, contexts)
        _compare_alternatives(tiered.selection, committed.sample or sample, committed, selection, rng, contexts)
        _attach_timings(tiered.selection)
        return SelectionOutcome(tiered.selection, committed, tiered.committed_tier,
                                [a.to_record() for a in tiered.attempted_tiers])

    tier = build_tier(selection.measure, selection, plot_factory=plot_factory, events=events)
    _set_oracle([tier], oracle)
    tier.sample = (tier_samples or {}).get(tier.name)
    logger.info(f"[*] Greedy forward selection ({label}, tier {tier.name})")
    result = greedy_forward_selection(tier.sample or sample, tier, selection.resolved_n_permutations, selection.alpha,
                                      rng=rng, min_samples_per_dimension=selection.min_samples_per_dimension,
                                      information_checks=selection.information_checks)
    _assign_outcomes(result, selection)
    _shrink(result, tier.sample or sample, tier, selection, rng)
    _compare_alternatives(result, tier.sample or sample, tier, selection, rng)
    _attach_timings(result)
    return SelectionOutcome(result, tier)


def _assign_outcomes(result: SelectionResult | None, selection: SelectionConfig) -> None:
    """Each step's outcome, from its test's decision alone (greedy.step_outcome)."""
    if result is None:
        return
    for step in result.trajectory:
        step.outcome = step_outcome(step, selection.alpha)


def _attach_timings(result: SelectionResult | None) -> None:
    """The wall-clock time of each stage so far (model_selection.timing)."""
    if result is not None:
        result.timings = timing.records()


def _shrink(result: SelectionResult | None, sample: SelectionSample, tier: Tier, selection: SelectionConfig,
            rng: np.random.Generator, tiers: dict | None = None) -> None:
    """The backward pass (selection.backward), from an independent random
    stream so that later steps' draws are unchanged. Without it, the final
    set is the forward selection."""
    if result is None:
        return
    if selection.backward_pass and not result.tier_rejected and not result.ill_posed:
        with timing.timed("backward pass"):
            backward_pass(result, sample, tier, selection.resolved_n_permutations, selection.alpha,
                          rng.spawn(1)[0], tiers)
    else:
        result.forward_selected = [st.formulation for st in result.trajectory if st.accepted]


def _compare_alternatives(result: SelectionResult, sample: SelectionSample, tier: Tier, selection: SelectionConfig,
                          rng: np.random.Generator, tiers: dict | None = None) -> None:
    """The comparisons of each selected formulation with the other candidates,
    the equally supported sets and the class of every formulation
    (selection.equivalence), from an independent random stream so that later
    steps' draws are unchanged. In cascade mode, tiers holds every tier with
    its sample, and each formulation is compared with the tier that accepted
    it."""
    if not selection.equivalence_checks or result.tier_rejected or result.ill_posed or not result.trajectory:
        return
    stream = rng.spawn(1)[0]
    if result.selected:
        with timing.timed("comparisons with the formulations not selected"):
            result.equivalence = information_equivalence(result, sample, tier, selection.resolved_n_permutations,
                                                         selection.alpha, stream, tiers)
        with timing.timed("equally supported sets"):
            result.equivalent_sets = equally_supported_sets(result, result.equivalence, sample, tier,
                                                            selection.resolved_n_permutations, selection.alpha,
                                                            stream, tiers)
    bounds = _bounds(result, sample, tier, selection, stream)
    result.classes = formulation_classes(result, result.equivalence, result.equivalent_sets,
                                         list(sample.candidates), bounds)
    result.equivalent_sets_summary = summarize_sets(result, result.equivalence, result.equivalent_sets,
                                                    result.classes)
    logger.info(f"[i] {result.equivalent_sets_summary}")


def _bounds(result: SelectionResult, sample: SelectionSample, tier: Tier, selection: SelectionConfig,
            rng: np.random.Generator) -> dict | None:
    """The confidence bound on the contribution of each formulation not
    selected and not exchangeable, given the selected set, when selection
    ends in the linear tier on time steps (selection.resolution); None
    otherwise. The formulations are those formulation_classes would class as
    not selected; the bound is simultaneous over them."""
    from model_selection.selection.equivalence import _Context, _not_tested_reason
    from model_selection.selection.resolution import bounds_apply, contribution_bounds
    from model_selection.selection.tiers import tier_resamples
    from model_selection.statistics.significance.block_length import DEFAULT_RUN_LENGTH
    if not bounds_apply(tier, sample) or _not_tested_reason(result) is not None:
        return None
    partners = {c for s in result.equivalent_sets if s["supported"] and not s["selected"] for c in s["set"]}
    names = [f for f in sample.candidates if f not in result.selected and f not in partners]
    if not names:
        return None
    ctx = _Context(tier, sample)
    with timing.timed("confidence bounds of the formulations not selected"):
        return contribution_bounds({f: ctx.candidates[f] for f in names}, ctx.obs, ctx.z_test(list(result.selected)),
                                   floor=tier.effect_size_floor, alpha=selection.alpha,
                                   n_resamples=tier_resamples(tier, selection.resolved_n_permutations,
                                                              selection.alpha),
                                   rng=rng, time_positions=ctx.time_positions, dependence_lag=ctx.lag,
                                   grid_step=ctx.grid_step, run_length=getattr(tier.test, "run_length", DEFAULT_RUN_LENGTH))

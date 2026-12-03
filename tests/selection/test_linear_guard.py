"""The linear tier's level and validity test in selection: which tiers carry
the comparison with the nonlinear tier, the level alpha / 2 at which the
linear tier then decides everywhere, and the acceptance test each validity
test receives (selection.tiers, greedy, backward, equivalence)."""
import numpy as np
import pytest

import model_selection.selection.equivalence as eq
from model_selection.selection import SelectionConfig, SelectionSample, Tier, build_cascade, build_tier
from model_selection.selection.backward import backward_pass
from model_selection.selection.config import AdequacyConfig
from model_selection.selection.greedy import SelectionResult, SelectionStep, greedy_forward_selection, step_outcome
from model_selection.selection.tiers import AdequacyCheck, LINEAR_LEVEL_SHARE, tier_level, tier_resamples
from model_selection.statistics.adequacy.base import AdequacyTestOutcome
from model_selection.statistics.conditional_independence.base import ConditionalIndependenceTest, JointTestResult


# ---------------------------------------------------------------- which tier carries which test

def test_series_of_time_steps_get_the_comparison_and_the_half_level():
    tier = build_tier("linear", SelectionConfig(), AdequacyConfig())
    removal = [c for c in tier.adequacy_checks if c.stage == "removal"]
    assert len(removal) == 1 and removal[0].needs_acceptance and removal[0].needs_conditioning
    assert tier.level_share == LINEAR_LEVEL_SHARE == 0.5
    assert tier_level(tier, 0.05) == pytest.approx(0.025)


@pytest.mark.parametrize("kw", [dict(events=True), dict(multivariate=True)])
def test_events_and_several_features_keep_the_kernel_score_test_at_alpha(kw):
    tier = build_tier("linear", SelectionConfig(), AdequacyConfig(), **kw)
    removal = [c for c in tier.adequacy_checks if c.stage == "removal"]
    assert len(removal) == 1 and not removal[0].needs_acceptance and removal[0].labels_columns
    assert tier.level_share == 1.0


def test_without_the_cascade_and_in_the_other_tiers_the_level_is_alpha():
    assert build_tier("linear", SelectionConfig()).level_share == 1.0          # no validity test: no budget
    tiers = build_cascade(SelectionConfig(), AdequacyConfig(), False)
    assert [t.level_share for t in tiers] == [0.5, 1.0, 1.0]


def test_resamples_keep_the_monte_carlo_error_at_the_level():
    tier = build_tier("linear", SelectionConfig(), AdequacyConfig())
    assert tier_resamples(tier, 1900, 0.05) == 3900                             # 1,900 at 0.05 -> 3,900 at 0.025
    assert tier_resamples(build_tier("nonlinear", SelectionConfig(), AdequacyConfig()), 1900, 0.05) == 1900
    level = 0.025
    for n in (199, 999, 1900):
        m = tier_resamples(tier, n, 0.05)
        # The same relative standard error of the p-value at the level as n at alpha.
        assert np.sqrt(level * (1 - level) / m) / level <= np.sqrt(0.05 * 0.95 / n) / 0.05 + 1e-12


# ---------------------------------------------------------------- forward selection

class FixedTest(ConditionalIndependenceTest):
    """One candidate, a fixed observed value and a null whose p-value is p."""
    name = "fixed"

    def __init__(self, p_value, observed=0.5, effect=0.3):
        self.p_value, self.observed, self.effect = p_value, observed, effect
        self.results = []

    def run(self, candidates, obs, conditioning, n_resamples, rng, time_positions, dependence_lag, grid_step=None,
            period_starts=None):
        names = list(candidates)
        k = int(round(self.p_value * (n_resamples + 1))) - 1           # draws at or above the observed value
        null = np.full((n_resamples, len(names)), self.observed / 10)
        null[:k] = self.observed * 2
        res = JointTestResult(names, np.full(len(names), self.observed), null)
        self.results.append(res)
        return res

    def magnitude(self, candidate, obs, conditioning, time_positions, dependence_lag, observed, null_draws,
                  grid_step=None, period_starts=None):
        return self.effect, 0.0


def _sample(n=40, names=("a",)):
    rng = np.random.default_rng(0)
    return SelectionSample({nm: rng.normal(size=n) for nm in names}, rng.normal(size=n), np.arange(n), 0,
                           covariates=rng.normal(size=(n, 1)))


def _spy_check(adequate=True):
    seen = []

    def test(candidate, obs, conditioning, **kw):
        seen.append(kw)
        return AdequacyTestOutcome(tier_adequate=adequate, decision_reason="spy", p_value=0.01,
                                   details={"estimate": 0.0, "bound": 0.01, "margin": 0.05})
    return AdequacyCheck("nonlinear dependence on the selected formulations", test, needs_conditioning=True,
                         stage="removal", needs_acceptance=True), seen


@pytest.mark.parametrize("p,share,accepted", [(0.04, 0.5, False), (0.04, 1.0, True), (0.02, 0.5, True)])
def test_the_linear_tier_accepts_at_its_level(p, share, accepted):
    test = FixedTest(p)
    tier = Tier("linear", test, 0.02, level_share=share)
    res = greedy_forward_selection(_sample(), tier, 999, 0.05, rng=np.random.default_rng(1))
    step = res.trajectory[0]
    assert step.accepted == accepted and step.level == pytest.approx(0.05 * share)
    assert res.selected == (["a"] if accepted else [])
    if not accepted:
        assert step_outcome(step, 0.05) == "not_detected"               # p = 0.04 is above the level 0.025


def test_the_validity_test_receives_the_winners_acceptance_test():
    """The null of the maximum, the winner's own undivided draws, the tier's
    level and the tolerance alpha; the resamples are those of the level."""
    test = FixedTest(0.001)
    check, seen = _spy_check()
    tier = Tier("linear", test, 0.02, adequacy_checks=[check], level_share=0.5)
    res = greedy_forward_selection(_sample(names=("a", "b")), tier, 999, 0.05, rng=np.random.default_rng(1))
    first = test.results[0]
    acc = seen[0]["acceptance"]
    assert acc.level == pytest.approx(0.025) and acc.tolerance == 0.05 and acc.effect_size_floor == 0.02
    assert np.array_equal(acc.null, first.null.max(axis=1))
    winner = res.trajectory[0].formulation
    assert np.array_equal(acc.width, first.width_draws(first.index(winner)))
    assert first.null.shape[0] == tier_resamples(tier, 999, 0.05)
    assert res.trajectory[0].adequacy[0]["details"]["margin"] == 0.05      # the record keeps the details


def test_a_departing_validity_test_discards_the_trial():
    check, _ = _spy_check(adequate=False)
    tier = Tier("linear", FixedTest(0.001), 0.02, adequacy_checks=[check], level_share=0.5)
    res = greedy_forward_selection(_sample(), tier, 999, 0.05, rng=np.random.default_rng(1))
    assert res.tier_rejected and res.selected == [] and not res.escalation_continues


# ---------------------------------------------------------------- backward pass and comparisons

def _selection(names):
    steps = [SelectionStep(nm, 0.5, 0.001, True, i, 2, 0, effect=0.3, tier="linear") for i, nm in enumerate(names)]
    return SelectionResult(selected=list(names), trajectory=steps)


def test_the_backward_validity_test_judges_the_backward_test_itself(monkeypatch):
    calls = []

    def adds(tier, name, values, obs, z, n_permutations, rng, time_positions, lag, grid_step, alpha,
             period_starts=None, keep_null=False):
        calls.append((name, n_permutations, alpha, keep_null))
        out = {"p_value": 0.001, "effect": 0.3, "adds": True, "untestable": False}
        if keep_null:
            out.update(null_draws=np.arange(5.0), width_draws=np.arange(5.0) / 10)
        return out
    monkeypatch.setattr(eq, "_adds", adds)
    check, seen = _spy_check()
    tier = Tier("linear", FixedTest(0.001), 0.02, adequacy_checks=[check], level_share=0.5)
    sel = _selection(["a", "b"])
    backward_pass(sel, _sample(names=("a", "b")), tier, 999, 0.05, np.random.default_rng(1))
    # a's backward test ran once, at the tier's level and resamples, and its null reached the validity test.
    assert calls == [("a", tier_resamples(tier, 999, 0.05), pytest.approx(0.025), True)]
    acc = seen[0]["acceptance"]
    assert np.array_equal(acc.null, np.arange(5.0)) and np.array_equal(acc.width, np.arange(5.0) / 10)
    assert acc.level == pytest.approx(0.025) and acc.tolerance == 0.05
    assert sel.backward[0]["validity"][0]["details"]["margin"] == 0.05


def test_the_comparisons_use_the_tiers_level_and_resamples(monkeypatch):
    seen = []
    monkeypatch.setattr(eq, "_adds", lambda tier, name, values, obs, z, n, rng, t, lag, g, alpha, ps=None,
                        keep_null=False: seen.append((tier.name, n, alpha)) or
                        {"p_value": 0.5, "effect": 0.0, "adds": False, "untestable": False})
    sample = _sample(names=("a", "b", "c"))
    lin = Tier("linear", FixedTest(0.001), 0.02, level_share=0.5)
    non = Tier("nonlinear", FixedTest(0.001), 0.02)
    sel = _selection(["a"])
    eq.information_equivalence(sel, sample, lin, 999, 0.05, np.random.default_rng(1))
    eq.information_equivalence(sel, sample, non, 999, 0.05, np.random.default_rng(1))
    linear = [(n, a) for t, n, a in seen if t == "linear"]
    assert linear and all(n == tier_resamples(lin, 999, 0.05) and a == pytest.approx(0.025) for n, a in linear)
    assert all(a == pytest.approx(0.05) and n == 999 for t, n, a in seen if t == "nonlinear")
    records = eq.information_equivalence(sel, sample, lin, 999, 0.05, np.random.default_rng(1))
    assert records[0]["level"] == pytest.approx(0.025) and records[0]["alpha"] == 0.05


# ---------------------------------------------------------------- the comparison judges acceptances only

def test_the_comparison_runs_only_when_the_winner_would_be_accepted():
    """A false selection needs an acceptance: a winner below the level is not
    judged, and a departure the comparison would report cannot discard the
    trial; an accepted winner is judged."""
    check, seen = _spy_check(adequate=False)
    tier = Tier("linear", FixedTest(0.04), 0.02, adequacy_checks=[check], level_share=0.5)
    res = greedy_forward_selection(_sample(), tier, 999, 0.05, rng=np.random.default_rng(1))
    assert seen == [] and not res.tier_rejected and res.selected == []
    check, seen = _spy_check(adequate=False)
    tier = Tier("linear", FixedTest(0.04, effect=0.001), 0.02, adequacy_checks=[check], level_share=1.0)
    res = greedy_forward_selection(_sample(), tier, 999, 0.05, rng=np.random.default_rng(1))
    assert seen == [] and not res.tier_rejected                       # significant, but below the floor
    check, seen = _spy_check(adequate=False)
    tier = Tier("linear", FixedTest(0.001), 0.02, adequacy_checks=[check], level_share=0.5)
    res = greedy_forward_selection(_sample(), tier, 999, 0.05, rng=np.random.default_rng(1))
    assert len(seen) == 1 and res.tier_rejected


def test_the_backward_comparison_judges_only_a_formulation_that_would_be_kept(monkeypatch):
    def adds(tier, name, values, obs, z, n_permutations, rng, time_positions, lag, grid_step, alpha,
             period_starts=None, keep_null=False):
        out = {"p_value": 0.4, "effect": 0.0, "adds": False, "untestable": False}
        if keep_null:
            out.update(null_draws=np.arange(5.0), width_draws=np.arange(5.0) / 10)
        return out
    monkeypatch.setattr(eq, "_adds", adds)
    check, seen = _spy_check(adequate=False)
    tier = Tier("linear", FixedTest(0.001), 0.02, adequacy_checks=[check], level_share=0.5)
    sel = _selection(["a", "b"])
    backward_pass(sel, _sample(names=("a", "b")), tier, 999, 0.05, np.random.default_rng(1))
    assert seen == [] and "a" not in sel.selected                      # removed, without escalation


# ---------------------------------------------------------------- the note on the gap between alpha / 2 and alpha

def test_a_winner_between_the_tiers_level_and_alpha_is_noted():
    from model_selection.selection.stage import between_levels_notes
    for p, effect, share, expected in [(0.04, 0.3, 0.5, 1), (0.04, 0.001, 0.5, 0), (0.06, 0.3, 0.5, 0),
                                       (0.04, 0.3, 1.0, 0), (0.01, 0.3, 0.5, 0)]:
        tier = Tier("linear", FixedTest(p, effect=effect), 0.02, level_share=share)
        res = greedy_forward_selection(_sample(), tier, 999, 0.05, rng=np.random.default_rng(1))
        notes = between_levels_notes(res, 0.05)
        assert len(notes) == expected, (p, effect, share, notes)
        if expected:
            assert "'a'" in notes[0] and "would have been selected at alpha" in notes[0]

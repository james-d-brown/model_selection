"""
End-to-end tests of the experimental high-flow event pathway, alone and
through run_basin, on synthetic basins (no parquet or USGS access): real
event detection, FPCA, selection and serialization. The selection
mechanism itself is tested in tests/selection.
"""
import json
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from model_selection.experimental import EventConfig, FPCAConfig, POTConfig, run_high_flow_analysis
from model_selection.pipeline import (
    OutputConfig,
    basin_result_to_dict,
    high_flow_result_to_dict,
    pooled_result_to_dict,
    run_basin,
    run_pooled_analysis,
)
from model_selection.experimental.high_flow import outputs as hf_outputs
from model_selection.experimental.high_flow import pathway as hf_pathway
from model_selection.experimental.high_flow.diagnostics import basis_sensitivity_check
from model_selection.selection import SelectionConfig, build_tier
from model_selection.selection.greedy import SelectionResult, SelectionStep
from tests.fixtures.basins import make_synthetic_basin, make_synthetic_basin_with_gap

HF_EVENTS = EventConfig()


@pytest.mark.integration
def test_pipeline_runs_end_to_end_and_selects_informative_formulation():
    basin = make_synthetic_basin()
    result = run_basin(
        basin, SelectionConfig(n_neighbors=10, n_permutations=150, alpha=0.05, effect_size_floor=0.02),
        events=EventConfig(high_flow_quantile=0.90), run_high_flow=True, rng=np.random.default_rng(99),
    )
    assert result.gage == "TESTGAGE01"
    assert "formulation_informative" in result.pooled.selection.selected
    assert "formulation_noise" not in result.pooled.selection.selected
    assert result.high_flow is not None
    for pathway in (result.pooled, result.high_flow):
        r = pathway.pearson_correlation
        assert set(r) == {"formulation_informative", "formulation_noise"}
        assert r["formulation_informative"] > r["formulation_noise"]
        e = pathway.selection.unconditional_effect
        assert set(e) == set(r) and e["formulation_informative"] > e["formulation_noise"]
    t = result.pooled.pearson_correlation_transformed
    assert set(t) == set(result.pooled.pearson_correlation) and t["formulation_informative"] > t["formulation_noise"]
    json.dumps(basin_result_to_dict(result))


@pytest.mark.integration
@pytest.mark.parametrize("measure", ["linear", "nonlinear", "cmi"])
def test_pipeline_runs_end_to_end_across_all_measures(measure):
    basin = make_synthetic_basin(seed=4)
    result = run_basin(basin, SelectionConfig(measure=measure, n_permutations=50),
                       events=HF_EVENTS, run_high_flow=True, rng=np.random.default_rng(5))
    assert result.pooled.measure == measure
    assert result.high_flow is not None and result.high_flow.measure == measure
    as_dict = basin_result_to_dict(result)
    assert as_dict["pooled"]["measure"] == measure
    assert as_dict["high_flow"]["measure"] == measure
    json.dumps(as_dict)


def test_event_config_validates_its_values():
    with pytest.raises(ValueError, match="method"):
        EventConfig(method="bogus")
    with pytest.raises(ValueError, match="consensus"):
        EventConfig(consensus="bogus")


@pytest.mark.integration
def test_pipeline_cascade_runs_on_both_pathways():
    basin = make_synthetic_basin(seed=8, n_hours=3000, n_events=15)
    result = run_basin(basin, SelectionConfig(measure="cascade", n_permutations=30), events=HF_EVENTS,
                       run_high_flow=True, rng=np.random.default_rng(9))
    assert result.pooled.committed_tier in ("linear", "nonlinear", "cmi")
    assert result.high_flow.committed_tier in ("linear", "nonlinear", "cmi")
    assert len(result.high_flow.attempted_tiers) >= 1
    json.dumps(basin_result_to_dict(result))


@pytest.mark.integration
def test_high_flow_selection_override():
    basin = make_synthetic_basin(seed=10, n_hours=1500, n_events=8)
    result = run_basin(basin, SelectionConfig(measure="cascade", n_permutations=30),
                       events=EventConfig(),
                       high_flow_selection=SelectionConfig(measure="cmi", n_permutations=30),
                       run_high_flow=True, rng=np.random.default_rng(11))
    assert result.pooled.committed_tier in ("linear", "nonlinear", "cmi")
    assert result.high_flow.measure == "cmi"


def test_basis_sensitivity_check_skips_discarded_trials():
    """A trial discarded at round 2 still has round 1's accepted step last in
    its trajectory; the check must not mistake it for a rejection stop."""
    accepted_step = SelectionStep(formulation="model_a", association=0.5, p_value=0.001, accepted=True,
                                  n_selected_before=0, n_candidates_tested=1, dependence_lag=1)

    tier = build_tier("linear", SelectionConfig())
    for flags in ({"ill_posed": True}, {"tier_rejected": True}):
        selection = SelectionResult(selected=[], trajectory=[accepted_step], stopped_reason="test",
                                    unconditional_association={"model_a": 0.5}, **flags)
        assert basis_sensitivity_check(
            raw_formulations={}, obs=np.array([]), events=[], retained_event_ids=[],
            selection=selection, time_positions=np.array([]), tier=tier,
            n_permutations=10, alpha=0.05, dependence_lag=1, n_components=2,
            fpca_config=FPCAConfig(), reconstruction_by_series={}, rng=np.random.default_rng(0),
        ) is None


@pytest.mark.integration
def test_wasp_runs_end_to_end_and_selects_informative_formulation():
    """WASP finds about one event per storm, so the record needs enough storms
    for the test to have power: 45 here (the default fixture has 15)."""
    result = run_high_flow_analysis(
        make_synthetic_basin(n_hours=9000, n_events=45),
        SelectionConfig(measure="linear", n_permutations=200, effect_size_floor=0.02),
        events=EventConfig(method="wasp", high_flow_quantile=0.90),
        rng=np.random.default_rng(99))
    assert result.selection is not None
    assert "formulation_informative" in result.selection.selected
    assert "formulation_noise" not in result.selection.selected


@pytest.mark.integration
def test_min_peak_separation_accepted_by_high_flow_pathway():
    result = run_high_flow_analysis(make_synthetic_basin(), SelectionConfig(measure="linear", n_permutations=20),
                                    events=EventConfig(pot=POTConfig(min_peak_separation=6)),
                                    rng=np.random.default_rng(1))
    assert result.n_raw_consensus_events >= 0


def _real_result(basin):
    return run_high_flow_analysis(basin, SelectionConfig(measure="linear", n_permutations=10),
                                  rng=np.random.default_rng(1))


@pytest.mark.integration
def test_per_model_diagnostics_write_one_file_per_model():
    import model_selection.visualization.html as html_module
    import model_selection.experimental.visualization.hydrograph as hydro_module
    from model_selection.experimental.event_detection.pot.detector import detect_model_events
    basin = make_synthetic_basin()
    raw = {name: s.values for name, s in basin.formulations.items()}
    own_windows = {name: detect_model_events(v, quantile_threshold=0.9, recession_ratio=0.25) for name, v in raw.items()}
    result = _real_result(basin)
    with patch.object(hydro_module, "plot_basin_diagnostics", return_value=MagicMock()) as mock_plot, \
            patch.object(html_module, "write_standalone_html") as mock_write, \
            tempfile.TemporaryDirectory() as tmpdir:
        _, _, per_model = hf_outputs.write_high_flow_outputs(
            basin, result, OutputConfig(output_dir=tmpdir, per_model_plots=True),
            own_windows=own_windows, raw_formulations=raw)
    assert mock_plot.call_count == len(own_windows)
    assert mock_write.call_count == len(own_windows)
    assert set(per_model) == set(own_windows)
    for model_name, path in per_model.items():
        assert path.endswith(f"TESTGAGE01_high_flow_diagnostic_{model_name}.html")


@pytest.mark.integration
def test_per_model_diagnostics_off_by_default():
    import model_selection.experimental.visualization.hydrograph as hydro_module
    basin = make_synthetic_basin()
    result = _real_result(basin)
    with patch.object(hydro_module, "plot_basin_diagnostics", return_value=MagicMock()) as mock_plot, \
            tempfile.TemporaryDirectory() as tmpdir:
        _, _, per_model = hf_outputs.write_high_flow_outputs(basin, result, OutputConfig(output_dir=tmpdir))
    assert mock_plot.call_count == 0
    assert per_model == {}


@pytest.mark.integration
def test_high_flow_pathway_passes_own_windows_to_output_writer():
    basin = make_synthetic_basin()
    with patch.object(hf_pathway, "write_high_flow_outputs", wraps=hf_pathway.write_high_flow_outputs) as mock_out, \
            tempfile.TemporaryDirectory() as tmpdir:
        run_high_flow_analysis(basin, SelectionConfig(measure="linear", n_permutations=10),
                               output=OutputConfig(output_dir=tmpdir, per_model_plots=True, event_gallery=False,
                                                   assumption_plots=False),
                               rng=np.random.default_rng(1))
    assert mock_out.call_count == 1
    _, kwargs = mock_out.call_args
    assert set(kwargs["own_windows"]) == set(basin.formulations)
    assert kwargs["raw_formulations"] is not None


@pytest.mark.integration
@pytest.mark.parametrize("method", ["pot", "wasp"])
def test_high_flow_pathway_handles_a_data_gap(method):
    result = run_high_flow_analysis(
        make_synthetic_basin_with_gap(), SelectionConfig(measure="linear", n_permutations=10, effect_size_floor=0.02),
        events=EventConfig(method=method, high_flow_quantile=0.90),
        rng=np.random.default_rng(1))
    assert result.selection is not None


@pytest.mark.integration
def test_regularization_does_not_alter_association_input():
    """Interpolated values must never reach estimation: a gap-free basin and
    the same basin with a gap select the same formulation. WASP finds about one
    event per storm, so the record has 45 storms for the test to have power."""
    def run(basin):
        return run_high_flow_analysis(
            basin, SelectionConfig(measure="linear", n_permutations=200, effect_size_floor=0.02),
            events=EventConfig(method="wasp", high_flow_quantile=0.90),
            rng=np.random.default_rng(1))
    for result in (run(make_synthetic_basin(n_hours=9000, n_events=45)),
                   run(make_synthetic_basin_with_gap(n_hours=9000, n_events=45))):
        assert "formulation_informative" in result.selection.selected
        assert "formulation_noise" not in result.selection.selected


@pytest.mark.integration
def test_high_flow_reports_classes_and_a_meaningful_threshold_never_stops_selection():
    basin = make_synthetic_basin(n_hours=10000, n_events=40, seed=4)
    unset = run_high_flow_analysis(basin, SelectionConfig(measure="linear", n_permutations=200),
                                   rng=np.random.default_rng(1))
    d = high_flow_result_to_dict(unset)
    assert unset.selection is not None and "detectability" not in d
    assert all("detectability" not in s and "detectable_r2" not in s for s in d["high_flow_trajectory"])
    assert all(s["outcome"] in ("selected", "detected_below_floor", "not_detected")
               for s in d["high_flow_trajectory"])
    if unset.selection.selected:
        assert d["high_flow_classes"] is not None
    strict = run_high_flow_analysis(basin, SelectionConfig(measure="linear", n_permutations=200, meaningful_r2=0.5),
                                    rng=np.random.default_rng(1))
    assert strict.selection is not None  # the threshold never stops selection
    json.dumps(high_flow_result_to_dict(strict))


@pytest.mark.integration
def test_pathways_use_the_largest_decorrelation_lag():
    from model_selection.pipeline.shared import max_decorrelation_lag
    from model_selection.preprocessing.transforms import dependence_series
    basin = make_synthetic_basin(seed=8)
    sel = SelectionConfig(measure="linear", n_permutations=20)
    hf = run_high_flow_analysis(basin, sel, events=EventConfig(method="wasp", high_flow_quantile=0.90),
                                rng=np.random.default_rng(3))
    prepared = {k: dependence_series(s.values, index=s.index, seasonal=True) for k, s in basin.formulations.items()}
    prepared["observations"] = dependence_series(basin.obs.values, index=basin.obs.index, seasonal=True)
    lag_hf, _ = max_decorrelation_lag(prepared, sel.dependence_run_length)
    assert hf.min_temporal_lag == lag_hf  # the preparation is deterministic
    pooled = run_pooled_analysis(basin, sel, rng=np.random.default_rng(4))
    lag, _ = max_decorrelation_lag(prepared, sel.dependence_run_length)
    assert pooled.min_temporal_lag == lag


@pytest.mark.integration
def test_seasonal_conditioning_is_disabled_on_a_record_shorter_than_three_years():
    """On a 125-day record the calendar day does not recur, so neither pathway
    conditions on it; both say why and raise a review flag."""
    from model_selection.pipeline.results import review_flags
    from model_selection.experimental.high_flow.pathway import run_high_flow_analysis
    basin = make_synthetic_basin(n_hours=3000, seed=2)
    sel = SelectionConfig(measure="linear", n_permutations=20)
    pooled = run_pooled_analysis(basin, sel, rng=np.random.default_rng(1))
    high_flow = run_high_flow_analysis(basin, sel, rng=np.random.default_rng(1))
    assert pooled_result_to_dict(pooled)["seasonal_conditioning"] == {"enabled": False, "record_too_short": True,
                                                                      "harmonics_first_round": None}
    assert high_flow_result_to_dict(high_flow)["seasonal_conditioning"]["enabled"] is False
    for result in (pooled, high_flow):
        assert any("fewer than the 3 needed to describe the seasonal cycle" in n for n in result.notes)
        assert "seasonal_record_too_short" in [f["code"] for f in review_flags(result)]


@pytest.mark.integration
def test_high_flow_dependence_lag_is_adjusted_for_the_time_of_year_by_default_and_can_be_disabled():
    from model_selection.pipeline import SeasonalConfig
    from model_selection.pipeline.results import high_flow_result_to_dict
    basin = make_synthetic_basin(seed=10)
    sel = SelectionConfig(measure="linear", n_permutations=20)
    ev = EventConfig(method="wasp", high_flow_quantile=0.90)
    on = run_high_flow_analysis(basin, sel, events=ev, rng=np.random.default_rng(1))
    off = run_high_flow_analysis(basin, sel, events=ev, rng=np.random.default_rng(1),
                                 seasonal=SeasonalConfig(enabled=False))
    assert high_flow_result_to_dict(on)["seasonal_conditioning"]["enabled"] is True
    assert high_flow_result_to_dict(off)["seasonal_conditioning"]["enabled"] is False
    assert any("minus its fit on the seasonal phase" in n for n in on.notes)
    assert any("with its seasonal cycle" in n for n in off.notes)


@pytest.mark.integration
def test_basis_sensitivity_check_repeats_the_stopping_round_with_the_main_features():
    """Each alternative basis describes every series exactly as the main
    sample does (duration feature included), and the K bases are tested at
    alpha / K."""
    from model_selection.experimental.high_flow import diagnostics as hf_diagnostics
    basin = make_synthetic_basin(seed=3)
    shapes = []
    real = hf_diagnostics.event_feature_matrices

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        shapes.append(out[0].shape[1])
        return out

    with patch.object(hf_diagnostics, "event_feature_matrices", side_effect=spy):
        result = run_high_flow_analysis(
            basin, SelectionConfig(measure="linear", n_permutations=50), rng=np.random.default_rng(2))
    check = result.basis_sensitivity_check
    assert check is not None
    remaining = set(basin.formulations) - set(check["selected"])
    assert {b["basis"] for b in check["per_basis"]} == remaining
    assert check["level"] == pytest.approx(0.05 / len(remaining))
    assert shapes and all(d == result.n_components for d in shapes)


@pytest.mark.integration
def test_an_observation_gap_keeps_the_event_and_a_formulation_gap_removes_it():
    basin = make_synthetic_basin(seed=6)
    first = run_high_flow_analysis(basin, SelectionConfig(measure="linear", n_permutations=20),
                                   rng=np.random.default_rng(4))
    event = first.high_flow_events[0]
    gapped = make_synthetic_basin(seed=6)
    gapped.obs.iloc[event.peak_index] = np.nan
    second = run_high_flow_analysis(gapped, SelectionConfig(measure="linear", n_permutations=20),
                                    rng=np.random.default_rng(4))
    assert second.high_flow_power["n_events_with_observation_gaps"] >= 1
    assert event.start_time in {ev.start_time for ev in second.high_flow_events}
    sim_gap = make_synthetic_basin(seed=6)
    next(iter(sim_gap.formulations.values())).iloc[event.peak_index] = np.nan
    third = run_high_flow_analysis(sim_gap, SelectionConfig(measure="linear", n_permutations=20),
                                   rng=np.random.default_rng(4))
    assert third.high_flow_power["n_events_with_missing_values"] >= 1
    assert all(not (ev.start <= event.peak_index <= ev.end) for ev in third.high_flow_events)


@pytest.mark.integration
def test_both_pathways_use_one_common_basis_and_flag_a_formulation_with_missing_values():
    """Missing values in a formulation where the observations exist remove
    those timesteps from every series in both pathways, and are flagged."""
    from model_selection.pipeline.results import review_flags
    basin = make_synthetic_basin(seed=7)
    name = next(iter(basin.formulations))
    basin.formulations[name].iloc[200:260] = np.nan
    basin.obs.iloc[900:950] = np.nan
    result = run_basin(basin, SelectionConfig(measure="linear", n_permutations=20), run_high_flow=True, rng=np.random.default_rng(5))
    for pathway in (result.pooled, result.high_flow):
        mv = pathway.missing_values
        assert mv["n_common_timesteps"] == len(basin.obs) - 110
        assert mv["excluded_by_formulation"][name] == 60
        assert "formulation_missing_values" in {f["code"] for f in review_flags(pathway)}
    assert result.pooled.n_complete_timesteps == len(basin.obs) - 110
    for ev in result.high_flow.high_flow_events:  # a formulation's gap removes the events it touches
        assert not (ev.start <= 259 and ev.end >= 200)


@pytest.mark.integration
def test_event_detection_uses_each_formulations_own_values_where_observations_are_missing():
    """Masking a formulation where the observations are missing would replace
    its real values with interpolated ones; detection uses its own values,
    and an observation gap is handled when the observed curve is scored."""
    captured = {}
    real = hf_pathway.detect_events_for_series

    def spy(series, config):
        captured.setdefault(series.name, series)
        return real(series, config)

    basin = make_synthetic_basin(seed=9)
    for name, s in basin.formulations.items():
        s.name = name
    basin.obs.iloc[1000:1100] = np.nan
    with patch.object(hf_pathway, "detect_events_for_series", side_effect=spy):
        result = run_high_flow_analysis(basin, SelectionConfig(measure="linear", n_permutations=20),
                                        rng=np.random.default_rng(6))
    for name in basin.formulations:
        assert captured[name].iloc[1000:1100].notna().all()
    assert result.selection is not None


@pytest.mark.integration
def test_phase_grid_defaults_to_the_longest_event_and_keeps_peaks():
    """No event curve is resampled onto fewer points than it has, so peaks
    are not lost between grid points."""
    from model_selection.experimental.fpca.fpca import phase_normalize
    basin = make_synthetic_basin(seed=10)
    result = run_high_flow_analysis(basin, SelectionConfig(measure="linear", n_permutations=20),
                                    rng=np.random.default_rng(7))
    longest = max(ev.duration_timesteps for ev in result.high_flow_events)
    assert result.fpca_n_grid >= longest
    for ev in result.high_flow_events:
        curve = basin.obs.values[ev.start:ev.end + 1]
        assert phase_normalize(curve, result.fpca_n_grid).max() >= 0.9 * curve.max()


def test_roughness_penalty_is_the_same_functional_on_any_grid():
    """The penalty discretizes the integrated squared second derivative
    relative to the integrated square, so a given lambda means the same
    smoothing on coarse and fine grids: for sin(2 pi t) the ratio is (2 pi)^4."""
    from model_selection.experimental.fpca.fpca import roughness_penalty_matrix
    for n in (60, 240, 2000):
        t = np.linspace(0, 1, n)
        v = np.sin(2 * np.pi * t)
        ratio = (v @ roughness_penalty_matrix(n) @ v) / (v @ v)
        assert ratio == pytest.approx((2 * np.pi) ** 4, rel=0.06)


@pytest.mark.integration
def test_high_flow_run_without_usable_events_is_flagged_untestable():
    """Formulations in which the detector finds no peaks give no consensus
    events; selection is not run, and the result says so with the untestable
    flag. White noise is too fast for WASP to resolve any peak."""
    from model_selection.pipeline.results import review_flags
    basin = make_synthetic_basin(seed=10)
    a = basin.formulations["formulation_noise"]
    basin.formulations = {"a": a, "b": a.iloc[::-1].set_axis(a.index)}
    result = run_high_flow_analysis(basin, SelectionConfig(n_permutations=30, seed=2), events=HF_EVENTS)
    assert result.selection is None
    assert "untestable" in [f["code"] for f in review_flags(result)]


def test_registration_covariates_are_the_log_window_length_and_the_peak_position():
    from types import SimpleNamespace
    from model_selection.experimental.high_flow.event_sample import registration_covariates
    events = [SimpleNamespace(event_id=3, start=10, end=29, peak_index=15),
              SimpleNamespace(event_id=7, start=100, end=100 + 199, peak_index=100 + 199)]
    reg = registration_covariates(events, [7, 3])
    assert reg.shape == (2, 2)
    assert reg[0] == pytest.approx([np.log(200), 1.0]) and reg[1] == pytest.approx([np.log(20), 5 / 19])


@pytest.mark.integration
def test_events_with_observation_gaps_stay_in_the_sample():
    basin = make_synthetic_basin(n_hours=20000, n_events=80, seed=4)
    complete = run_high_flow_analysis(basin, SelectionConfig(measure="linear", n_permutations=20),
                                      rng=np.random.default_rng(1))
    peaks = [ev.peak_index for ev in complete.high_flow_events if ev.duration_timesteps >= 20][:10]
    obs = basin.obs.copy()
    for p in peaks:  # gauge failures at the peaks of ten events
        obs.iloc[p - 2:p + 3] = np.nan
    gapped_basin = type(basin)(gage=basin.gage, formulations=basin.formulations, obs=obs)
    gapped = run_high_flow_analysis(gapped_basin, SelectionConfig(measure="linear", n_permutations=20),
                                    rng=np.random.default_rng(1))
    assert len(gapped.high_flow_events) == len(complete.high_flow_events)
    d = high_flow_result_to_dict(gapped)
    assert any("gaps in the observations" in n for n in d["notes"])


@pytest.mark.integration
def test_wasp_flags_a_series_whose_scale_range_is_too_short():
    """The noise formulation's e-folding time is under one step, so WASP
    cannot resolve its events; the result says which series."""
    from model_selection.pipeline.results import review_flags
    basin = make_synthetic_basin(seed=6)
    result = run_high_flow_analysis(basin, SelectionConfig(measure="linear", n_permutations=20, seed=1),
                                    events=EventConfig(method="wasp"))
    flags = {f["code"]: f["message"] for f in review_flags(result)}
    assert "wasp_scale_range_too_short" in flags and "formulation_noise" in flags["wasp_scale_range_too_short"]
    assert "formulation_informative" not in flags["wasp_scale_range_too_short"]


@pytest.mark.integration
def test_crowded_events_shorten_only_the_theiler_window(monkeypatch):
    """With the decorrelation length as the rule for dependence between
    events, where the dependence lag would leave an event fewer permutation
    partners than its neighbourhood needs, the high-flow event pathway shortens the free-form tier's
    Theiler window; the selection sample keeps the full dependence lag, which
    every other test uses. With clusters there is nothing to shorten: only an
    event's own cluster is excluded."""
    import model_selection.experimental.high_flow.pathway as pathway_module
    captured = {}
    real = pathway_module.run_selection_stage

    def spy(sample, selection, *args, **kwargs):
        captured["lag"], captured["window"] = sample.dependence_lag, selection.theiler_window
        return real(sample, selection, *args, **kwargs)

    monkeypatch.setattr(pathway_module, "run_selection_stage", spy)
    # 15 events in 3000 hours: a 1200-hour lag leaves each event few partners outside it.
    # A neighbourhood of 5 needs 4 partners, so the window must shorten (the default of 2 needs one).
    result = run_high_flow_analysis(make_synthetic_basin(n_hours=3000, n_events=15),
                                    SelectionConfig(measure="linear", n_permutations=20, min_temporal_lag=1200,
                                                    n_neighbors=5),
                                    events=EventConfig(dependence="lag"), rng=np.random.default_rng(3))
    assert captured["lag"] == 1200
    assert captured["window"] is not None and captured["window"] < 1200
    assert any("Theiler window reduced from 1200" in note for note in result.notes)


@pytest.mark.integration
@pytest.mark.parametrize("rule", ["recession", "arrivals", "lag"])
def test_high_flow_dependence_rules(rule):
    """Each rule records which events are dependent. With clusters the
    tests count clusters as their independent units and check the terms
    between consecutive clusters; with the lag the events keep their peak
    positions and the dependence lag."""
    basin = make_synthetic_basin(seed=3, n_hours=6000, n_events=25)
    with tempfile.TemporaryDirectory() as tmpdir:
        result = run_high_flow_analysis(basin, SelectionConfig(measure="cascade", n_permutations=50),
                                        events=EventConfig(dependence=rule), output=OutputConfig(output_dir=tmpdir),
                                        rng=np.random.default_rng(4))
    record = result.event_dependence
    assert record["rule"] == rule
    json.dumps(high_flow_result_to_dict(result))
    step = result.selection.trajectory[0]
    if rule == "lag":
        assert record["dependence_lag"] == result.min_temporal_lag and step.dependence_lag == result.min_temporal_lag
        assert "cluster_terms_correlation" not in (step.dependence or {})
    else:
        assert record["n_samples"] == len(result.high_flow_events) and record["n_clusters"] <= record["n_samples"]
        assert step.dependence_lag == 2 and step.dependence["n_clusters"] == record["n_clusters"]
        assert step.dependence["n_blocks"] == record["n_clusters"] and step.dependence["independent_units"]
        assert "gaps_between_clusters_hours" in record
        if rule == "arrivals":
            assert 0 < record["extremal_index"] <= 1 and record["run_length_hours"] >= 0


def test_recession_clusters_chain_events_whose_windows_overlap():
    """Events built from overlapping widened windows share a cluster."""
    from model_selection.experimental.event_detection.windows import ExpandedEvent
    events = [ExpandedEvent(0, 0, 9, 10, peak_index=5, widened_start=0, widened_end=14),
              ExpandedEvent(1, 10, 20, 11, peak_index=15, widened_start=8, widened_end=20),
              ExpandedEvent(2, 40, 50, 11, peak_index=45, widened_start=40, widened_end=50)]
    positions, lag, labels, record = hf_pathway.event_dependence("recession", events, [0, 1, 2], 500, 1.0)
    assert list(labels) == [0, 0, 1] and positions[0] == positions[1] and positions[2] - positions[1] >= lag
    assert record["n_clusters"] == 2 and record["gaps_between_clusters_hours"]["shortest"] == 20.0
    # Retaining only the first and last event keeps them apart.
    _, _, labels, _ = hf_pathway.event_dependence("recession", events, [0, 2], 500, 1.0)
    assert list(labels) == [0, 1]
    positions, lag, labels, record = hf_pathway.event_dependence("lag", events, [0, 1, 2], 500, 1.0)
    assert labels is None and lag == 500 and list(positions) == [5, 15, 45]


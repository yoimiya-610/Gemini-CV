from dataclasses import replace

import numpy as np
import pytest

from echem_screening.aesw import AESWConfig, CurrentMode, Method, ReactionClass, Status, analyze_esw
from echem_screening.aesw.config import CycleConfig, PreprocessConfig, ThresholdConfig
from echem_screening.io import ElectrochemData, ExperimentMetadata, IRCompensationStatus
from echem_screening.preprocess import ScanDirection

from .synthetic import AREA_CM2, WALL_SLOPE, WALL_START_V, cv, gaussian, lsv, wall


@pytest.mark.parametrize("noise", [0.0, 0.002, 0.007])
def test_standard_wall_with_noise_and_drift_keeps_threshold_as_primary(noise):
    data = lsv(noise=noise, drift_per_v=0.13)
    config = AESWConfig(preprocess=PreprocessConfig(oxidation_stable_range_v=(0.83, 1.28)))
    result = analyze_esw(data, config)
    branch = result.cycles[0].branches[0]
    assert result.status is Status.PASS
    assert branch.events[0].classification is ReactionClass.SUSTAINED_REACTION
    assert result.E_red_first is None
    assert result.ESW_sustained is None
    assert result.E_ox_first == result.E_ox_sustained == branch.method_results[Method.THRESHOLD].potential_v
    expected = data.potential_v[0] + WALL_START_V + 0.1 / WALL_SLOPE
    assert result.E_ox_sustained == pytest.approx(expected, abs=0.004)
    assert result.confidence_score.basis == "heuristic"
    assert 0 <= result.confidence_score.score <= 100
    assert result.confidence_score.score == pytest.approx(sum(item.points for item in result.confidence_score.components))
    assert branch.method_results[Method.TANGENT].potential_v != result.E_ox_sustained


@pytest.mark.parametrize("scale", [1e-3, 1e2])
def test_current_scale_and_area_are_separate_configurable_quantities(scale):
    data = lsv(lambda x: scale * wall(x), baseline=scale * 0.02, drift_per_v=scale * 0.055, area_cm2=2.7)
    config = AESWConfig(threshold=ThresholdConfig(density_threshold_ma_cm2=scale * 0.1))
    result = analyze_esw(data, config)
    assert result.E_ox_sustained == pytest.approx(data.potential_v[0] + WALL_START_V + 0.025, abs=0.00015)
    assert result.cycles[0].branches[0].prepared.raw_signal[-1] == pytest.approx(data.current_a[-1] / 2.7 * 1000)


@pytest.mark.parametrize("direction, operator", [(ScanDirection.OXIDATION, ">"), (ScanDirection.REDUCTION, "<")])
def test_flat_scan_yields_directional_limits_without_numeric_boundaries(direction, operator):
    data = lsv(lambda x: np.zeros_like(x), direction=direction, stop_v=1.0)
    result = analyze_esw(data)
    branch = result.cycles[0].branches[0]
    assert result.status is Status.OUT_OF_RANGE
    assert not branch.events
    for bound in (branch.first, branch.sustained):
        assert bound.status is Status.OUT_OF_RANGE
        assert bound.potential_v is None
        assert bound.limit.operator == operator
        assert bound.limit.potential_v == pytest.approx(data.potential_v[-1])
    assert result.ESW_first is result.ESW_sustained is None


def test_local_peak_without_wall_yields_first_boundary_and_sustained_limit():
    result = analyze_esw(lsv(gaussian))
    assert result.first_window.oxidation.status is Status.PASS
    assert result.E_ox_first is not None
    assert result.sustained_window.oxidation.status is Status.OUT_OF_RANGE
    assert result.E_ox_sustained is None


def test_missing_area_fails_density_mode_and_protects_current_units():
    data = lsv(area_cm2=None)
    default = analyze_esw(data)
    assert default.status is Status.FAIL
    assert default.E_ox_sustained is None
    assert default.cycles[0].branches[0].prepared is None
    assert any("ELECTRODE_AREA_REQUIRED" in warning for warning in default.warnings)
    supplied = analyze_esw(data, AESWConfig(metadata=ExperimentMetadata(electrode_area_cm2=AREA_CM2)))
    config = AESWConfig(mode="current", threshold=ThresholdConfig(current_threshold_a=0.1 * AREA_CM2 / 1000))
    current = analyze_esw(data, config)
    assert current.mode is CurrentMode.CURRENT
    assert current.E_ox_sustained == pytest.approx(supplied.E_ox_sustained, abs=1e-12)
    assert current.signal_unit == "A"
    assert current.charge_unit == "C"
    assert any("CURRENT_MODE" in warning for warning in current.warnings)
    branch = current.cycles[0].branches[0]
    np.testing.assert_array_equal(branch.prepared.raw_signal, data.current_a)
    assert branch.events[0].charge_unit == "C"


def test_sensitivity_uses_distinct_thresholds_and_repeats_default_result():
    result = analyze_esw(lsv())
    branch = result.cycles[0].branches[0]
    assert [row.threshold for row in branch.sensitivity] == [0.01, 0.05, 0.1, 0.5]
    onsets = [row.method_a.potential_v for row in branch.sensitivity]
    assert all(np.diff(onsets) > 0)
    assert branch.sensitivity[2].sustained == branch.sustained


def test_short_earlier_peak_prevents_a_false_confirmed_first_boundary():
    data = lsv(lambda x: gaussian(x, center=0.37, sigma=0.004, height=0.6) + wall(x), step_v=0.001)
    result = analyze_esw(data)
    branch = result.cycles[0].branches[0]
    assert branch.events[0].classification is ReactionClass.LOCAL_PEAK
    assert branch.first.status is Status.REVIEW
    assert branch.first.potential_v is None
    assert branch.first.candidate_v < result.E_ox_sustained


def test_multi_cycle_peak_decay_and_operational_windows():
    data = cv()
    result = analyze_esw(data)
    assert [cycle.cycle for cycle in result.cycles] == [7, 9]
    assert result.report_cycle == 7
    expected_red = 1.9 - (1.03 + 0.1 / 3.6)
    expected_ox = 0.3 + 0.95 + 0.1 / 4
    assert result.E_red_sustained == pytest.approx(expected_red, abs=0.001)
    assert result.E_ox_sustained == pytest.approx(expected_ox, abs=0.001)
    # 这个组合的首次氧化峰早于还原边界，因此仅持续窗口围成正区间。
    assert result.ESW_first is None
    assert "positive" in result.first_window.reason
    assert result.ESW_sustained == pytest.approx(expected_ox - expected_red, abs=0.001)
    (comparison,) = result.cycle_comparisons
    oxidation = next(item for item in comparison.directions if item.direction is ScanDirection.OXIDATION)
    (change,) = oxidation.peak_changes
    assert change.potential_change_v == pytest.approx(0.008, abs=0.0006)
    assert change.signal_magnitude_ratio == pytest.approx(0.28 / 0.72, rel=0.01)
    assert change.charge_magnitude_ratio == pytest.approx(0.28 / 0.72, rel=0.01)
    assert oxidation.sustained_onset_change_v == pytest.approx(0.080, abs=0.001)
    assert "FIRST_CYCLE_PEAK_DECAY" in oxidation.behaviors
    assert "PERSISTENT_SUSTAINED_RESPONSE" in oxidation.behaviors
    assert "POSSIBLE_PASSIVATION" in oxidation.behaviors
    assert comparison.sustained_width_change_v == pytest.approx(0.080, abs=0.001)
    assert any(part.name == "repeatability" for part in result.confidence_score.components)
    reported = analyze_esw(data, AESWConfig(cycles=CycleConfig(report_cycle=9)))
    assert reported.report_cycle == 9
    assert reported.E_ox_sustained - result.E_ox_sustained == pytest.approx(0.080, abs=0.001)


def test_comparable_cv_can_report_two_positive_windows():
    data = cv(peak_centers=(0.68, 0.69))
    result = analyze_esw(data)
    assert result.ESW_first == pytest.approx(result.E_ox_first - result.E_red_first)
    assert result.ESW_sustained == pytest.approx(result.E_ox_sustained - result.E_red_sustained)
    assert 0 < result.ESW_first < result.ESW_sustained
    assert result.status is Status.PASS


@pytest.mark.parametrize("options, message", [({"reference": None}, "reference"), ({"reverse_rate": 0.18}, "scan rates")])
def test_incomparable_cv_conditions_disallow_numeric_window_width(options, message):
    data = cv(peak_centers=(0.68, 0.69), **options)
    result = analyze_esw(data)
    assert result.E_ox_sustained is not None and result.E_red_sustained is not None
    assert result.ESW_first is result.ESW_sustained is None
    assert message in result.sustained_window.reason
    assert result.status is Status.REVIEW


def test_reversal_history_is_reported_without_mixing_scan_directions():
    result = analyze_esw(cv(peak_heights=(0.5,), peak_centers=(0.68,), wall_starts=(0.95,), wall_slopes=(4.0,), reversal_tail=True))
    first, returned = result.cycles[0].branches
    assert first.raw.direction is ScanDirection.OXIDATION and returned.raw.direction is ScanDirection.REDUCTION
    assert returned.prepared.background_fit.shifted_after_reversal
    assert any("SCAN_HISTORY" in warning for warning in returned.warnings)
    assert returned.prepared.raw_signal[0] > 0


@pytest.mark.parametrize("slope", [0.8, 0.4])
def test_algorithm_disagreement_warns_instead_of_averaging(slope):
    data = lsv(lambda x: wall(x, start=0.6, slope=slope), stop_v=1.4)
    result = analyze_esw(data)
    branch = result.cycles[0].branches[0]
    a = branch.first_method_results[Method.THRESHOLD].potential_v
    c = branch.first_method_results[Method.TANGENT].potential_v
    assert a - c > 0.1
    assert result.E_ox_first is None
    assert branch.first.candidate_v == pytest.approx(a)
    assert any("METHOD_DISAGREEMENT" in warning for warning in result.warnings)
    assert any("method onsets differ" in reason for reason in branch.first.confidence_score.deductions)


def test_ir_metadata_preserves_reported_potential_and_short_scan_fails():
    data = lsv()
    meta = replace(data.metadata, uncompensated_resistance_ohm=12.0, ir_compensation_status=IRCompensationStatus.APPLIED)
    result = analyze_esw(replace(data, metadata=meta))
    assert result.E_ox_sustained == pytest.approx(analyze_esw(data).E_ox_sustained)
    assert any("IR_METADATA" in warning for warning in result.warnings)
    assert analyze_esw(lsv(stop_v=0.065)).status is Status.FAIL


def test_input_validation_detects_nonfinite_data_and_invalid_time_order():
    with pytest.raises(ValueError, match="nonfinite"):
        ElectrochemData([0.0, 1.0], [0.0, 1.0], [0.0, np.nan])
    with pytest.raises(ValueError, match="strictly increasing"):
        ElectrochemData([1.0, 0.0], [0.0, 1.0], [0.0, 0.1])

from dataclasses import replace

import numpy as np
import pytest

from echem_screening.aesw import (
    AESWConfig, MethodStatus, detect_derivative, detect_tangent, detect_threshold, prepare_branch,
)
from echem_screening.aesw.config import ThresholdConfig
from echem_screening.preprocess import ScanDirection, split_scan_branches

from .synthetic import WALL_SLOPE, WALL_START_V, gaussian, lsv, wall


def _prepared(data, config):
    return prepare_branch(split_scan_branches(data, config.preprocess.scan)[0], data.metadata, config)


@pytest.mark.parametrize("direction", list(ScanDirection))
def test_methods_bound_threshold_derivative_and_tangent_against_separate_truths(direction):
    data = lsv(direction=direction, drift_per_v=0.22)
    config = AESWConfig()
    branch = _prepared(data, config)
    truth = lambda x: data.potential_v[0] + direction.sign * x
    method_a = detect_threshold(branch, config)
    method_b = detect_derivative(branch, config)
    method_c = detect_tangent(branch, config)
    assert method_a.status is method_b.status is method_c.status is MethodStatus.AVAILABLE
    assert method_a.effective_threshold == 0.1
    assert method_a.threshold_unit == "mA/cm²"
    assert method_a.potential_v == pytest.approx(truth(WALL_START_V + 0.1 / WALL_SLOPE), abs=0.00015)
    assert method_b.potential_v == pytest.approx(truth(WALL_START_V), abs=0.012)
    assert method_b.derivative_peak == pytest.approx(WALL_SLOPE, abs=0.4)
    assert method_b.derivative_at_onset == pytest.approx(method_b.effective_threshold)
    assert method_c.potential_v == pytest.approx(truth(WALL_START_V), abs=0.004)
    diagnostics = method_c.tangent
    assert diagnostics.background_fit.slope == pytest.approx(0.22, abs=1e-12)
    assert diagnostics.growth_fit.r_squared >= config.tangent.min_r_squared
    assert diagnostics.growth_fit.rmse < 0.01
    assert diagnostics.intersection_v == pytest.approx(method_c.potential_v)


def test_method_a_reports_short_candidates_and_applies_minimum_continuity():
    data = lsv(lambda x: gaussian(x, center=0.38, sigma=0.004, height=0.6) + wall(x), step_v=0.001)
    config = AESWConfig()
    result = detect_threshold(_prepared(data, config), config)
    assert len(result.candidates) == 2
    assert not result.candidates[0].meets_width
    assert result.candidates[1].meets_width
    assert result.potential_v == pytest.approx(data.potential_v[0] + WALL_START_V + 0.025, abs=0.001)


def test_method_a_uses_noise_floor_and_explicit_override():
    data = lsv(noise=0.035)
    config = AESWConfig(threshold=ThresholdConfig(density_threshold_ma_cm2=0.03))
    branch = _prepared(data, config)
    default = detect_threshold(branch, config)
    higher = detect_threshold(branch, config, absolute_threshold=0.4)
    assert default.effective_threshold == pytest.approx(5 * branch.background_fit.noise_sigma)
    assert higher.effective_threshold == pytest.approx(0.4)
    assert higher.potential_v > default.potential_v
    with pytest.raises(ValueError, match="finite and positive"):
        detect_threshold(branch, config, absolute_threshold=0)


@pytest.mark.parametrize("method", [detect_threshold, detect_derivative, detect_tangent])
def test_independent_methods_reject_a_configuration_in_different_signal_units(method):
    branch = _prepared(lsv(), AESWConfig())
    current = AESWConfig(mode="current", threshold=ThresholdConfig(current_threshold_a=0.0001))
    with pytest.raises(ValueError, match="must match the prepared branch signal unit"):
        method(branch, current)


@pytest.mark.parametrize("signal", [lambda x: np.zeros_like(x), lambda x: 0.025 * x])
def test_methods_are_unavailable_without_growth_evidence(signal):
    data = lsv(signal)
    config = AESWConfig()
    branch = _prepared(data, config)
    for method in (detect_threshold, detect_derivative, detect_tangent):
        result = method(branch, config)
        assert result.status is MethodStatus.UNAVAILABLE
        assert result.potential_v is None
        assert result.reason


def test_auxiliary_methods_restrict_search_to_requested_event():
    data = lsv(lambda x: gaussian(x) + wall(x))
    config = AESWConfig()
    branch = _prepared(data, config)
    origin = data.potential_v[0]
    selection = (origin + 0.71, origin + 1.0)
    for method in (detect_threshold, detect_derivative, detect_tangent):
        result = method(branch, config, potential_range_v=selection)
        assert result.status is MethodStatus.AVAILABLE
        assert abs(result.potential_v - (origin + WALL_START_V)) < 0.03


def test_tangent_rejects_growth_when_no_linear_window_meets_the_fit_requirements():
    data = lsv(lambda x: np.maximum(0, np.exp(40 * (x - 0.78)) - 1) * 0.01, stop_v=1.0)
    config = AESWConfig()
    config = replace(config, tangent=replace(config.tangent, min_r_squared=0.997))
    result = detect_tangent(_prepared(data, config), config)
    assert result.status is MethodStatus.UNAVAILABLE
    assert result.tangent is None

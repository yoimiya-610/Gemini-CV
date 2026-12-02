from dataclasses import replace

import numpy as np
import pytest
from scipy.special import erf

from echem_screening.aesw import AESWConfig, ReactionClass, Status, analyze_esw, classify_events, prepare_branch
from echem_screening.aesw.intervals import background_intervals
from echem_screening.preprocess import ScanDirection, split_scan_branches

from .synthetic import PEAK_CENTER_V, PEAK_HEIGHT, PEAK_SIGMA_V, SCAN_RATE_V_S, gaussian, lsv, wall


@pytest.mark.parametrize("direction", list(ScanDirection))
def test_local_peak_features_use_continuous_potential_and_signed_charge(direction):
    data = lsv(lambda x: gaussian(x) + wall(x), direction=direction)
    config = AESWConfig()
    raw = split_scan_branches(data)[0]
    branch = prepare_branch(raw, data.metadata, config)
    local, sustained = classify_events(branch, config)
    assert local.classification is ReactionClass.LOCAL_PEAK
    assert sustained.classification is ReactionClass.SUSTAINED_REACTION
    (peak,) = local.peaks
    origin = data.potential_v[0]
    expected_peak = origin + direction.sign * PEAK_CENTER_V
    assert peak.potential_v == pytest.approx(expected_peak, abs=0.00025)
    assert peak.potential_v != peak.discrete_potential_v
    assert abs(peak.potential_v - expected_peak) < abs(peak.discrete_potential_v - expected_peak)
    assert data.potential_v[peak.raw_index] == pytest.approx(peak.discrete_potential_v)
    assert peak.signal_at_peak == pytest.approx(direction.sign * PEAK_HEIGHT, rel=0.005)
    assert peak.prominence == pytest.approx(PEAK_HEIGHT, rel=0.005)
    expected_fwhm = 2 * PEAK_SIGMA_V * np.sqrt(2 * np.log(2))
    assert peak.fwhm_v == pytest.approx(expected_fwhm, rel=0.015)
    assert peak.width_v > peak.fwhm_v
    z = PEAK_SIGMA_V * np.sqrt(2 * np.log(PEAK_HEIGHT / 0.1))
    expected_charge = direction.sign * PEAK_HEIGHT * PEAK_SIGMA_V * np.sqrt(2 * np.pi) * erf(z / (PEAK_SIGMA_V * np.sqrt(2))) / SCAN_RATE_V_S
    assert local.onset_v == pytest.approx(origin + direction.sign * (PEAK_CENTER_V - z), abs=0.0003)
    assert local.charge == pytest.approx(expected_charge, rel=0.005)
    assert local.charge_unit == "mC/cm²"
    assert local.recovery_fraction > 0.98
    assert local.recovery_interval.width_v >= config.events.min_recovery_width_v
    assert local.terminal_above_threshold_fraction is None


def test_multiple_local_peaks_separate_from_the_wall():
    data = lsv(lambda x: gaussian(x, center=0.29, sigma=0.018) + gaussian(x, center=0.53, sigma=0.021) + wall(x))
    result = analyze_esw(data)
    branch = result.cycles[0].branches[0]
    assert [event.classification for event in branch.events] == [
        ReactionClass.LOCAL_PEAK, ReactionClass.LOCAL_PEAK, ReactionClass.SUSTAINED_REACTION,
    ]
    assert len(result.local_peaks) == 2
    for event, center in zip(result.local_peaks, (0.29, 0.53)):
        assert event.peaks[0].potential_v == pytest.approx(data.potential_v[0] + center, abs=0.0004)
        assert event.recovery_interval.width_v >= 0.055
    assert result.E_ox_first < result.E_ox_sustained


@pytest.mark.parametrize("direction", list(ScanDirection))
@pytest.mark.parametrize("hold_dropout", [False, True], ids=["sweep", "hold-dropout"])
def test_monotonically_growing_peak_wall_overlap_requires_joint_evidence(direction, hold_dropout):
    wall_start = 0.69
    peak_center = 0.7967
    def overlapped(x):
        return wall(x, start=wall_start, slope=9.0) + gaussian(x, center=peak_center, sigma=0.019, height=0.22)

    assert np.all(np.diff(overlapped(np.linspace(0.70, 1.30, 601))) > 0)
    data = lsv(overlapped, direction=direction)
    if hold_dropout:
        baseline = analyze_esw(data).cycles[0].branches[0]
        background = baseline.prepared.background[-1] * data.metadata.electrode_area_cm2 / 1000
        data = replace(data, time_s=np.r_[data.time_s, data.time_s[-1] + 1],
                       potential_v=np.r_[data.potential_v, data.potential_v[-1]],
                       current_a=np.r_[data.current_a, background])
    result = analyze_esw(data)
    branch = result.cycles[0].branches[0]
    (event,) = branch.events
    assert event.classification is ReactionClass.OVERLAPPED
    assert event.terminal_dropout is hold_dropout
    assert branch.first.status is Status.REVIEW
    assert branch.sustained.status is Status.REVIEW
    assert branch.sustained.potential_v is None
    assert branch.sustained.candidate_v is not None
    (evidence,) = event.overlaps
    assert evidence.peak.potential_v == pytest.approx(data.potential_v[0] + direction.sign * peak_center, abs=0.006)
    assert evidence.envelope_height > 0.055
    assert evidence.curvature_at_shoulder < 0
    assert evidence.segmented_fit_gain >= 0.30
    assert branch.sustained.confidence_score.score < 80


def test_reverse_backtracking_bridges_short_dips_with_nonmonotone_terminal_current():
    def response(x):
        growth = np.minimum(wall(x, start=0.74, slope=6.0), 0.76)
        dip = gaussian(x, center=1.215, sigma=0.004, height=0.82)
        return gaussian(x, center=0.36) + growth - dip

    data = lsv(response, step_v=0.001)
    result = analyze_esw(data)
    events = result.cycles[0].branches[0].events
    assert [event.classification for event in events] == [ReactionClass.LOCAL_PEAK, ReactionClass.SUSTAINED_REACTION]
    assert len(events[-1].threshold_intervals) == 2
    assert events[-1].terminal_above_threshold_fraction < 1.0
    assert result.E_ox_sustained == pytest.approx(data.potential_v[0] + 0.74 + 0.1 / 6.0, abs=0.001)


def test_periodic_fluctuations_in_the_wall_are_not_an_isolated_shoulder():
    def oscillating_plateau(x):
        growth = np.minimum(wall(x, start=0.71, slope=7.0), 0.85)
        return growth * (1 + 0.12 * np.sin(143 * (x - 0.71)))

    result = analyze_esw(lsv(oscillating_plateau))
    (event,) = result.cycles[0].branches[0].events
    assert event.classification is ReactionClass.SUSTAINED_REACTION
    assert result.sustained_window.oxidation.status is Status.PASS


def test_sustained_event_charge_includes_terminal_hold_time():
    data = lsv()
    baseline = analyze_esw(data).cycles[0].branches[0].events[0]
    hold = 0.45
    held = replace(data, time_s=np.r_[data.time_s, data.time_s[-1] + hold],
                   potential_v=np.r_[data.potential_v, data.potential_v[-1]],
                   current_a=np.r_[data.current_a, data.current_a[-1]])
    branch = analyze_esw(held).cycles[0].branches[0]
    (event,) = branch.events
    assert event.charge - baseline.charge == pytest.approx(hold * branch.prepared.raw_corrected[-1])


@pytest.mark.parametrize("direction", list(ScanDirection))
@pytest.mark.parametrize("terminal_dropout", [False, True], ids=["stable-hold", "hold-dropout"])
def test_terminal_hold_checks_measured_current_without_changing_the_sweep_boundary(direction, terminal_dropout):
    data = lsv(direction=direction)
    default = AESWConfig()
    config = replace(default, quality=replace(default.quality, pass_score=.90))
    baseline = analyze_esw(data, config).cycles[0].branches[0]
    background = baseline.prepared.background[-1] * data.metadata.electrode_area_cm2 / 1000
    terminal_current = background if terminal_dropout else data.current_a[-1]
    hold_points = len(data.time_s) // 2
    held = replace(
        data, time_s=np.r_[data.time_s, data.time_s[-1] + np.linspace(.01, 1.0, hold_points)],
        potential_v=np.r_[data.potential_v, np.full(hold_points, data.potential_v[-1])],
        current_a=np.r_[data.current_a, np.linspace(data.current_a[-1], terminal_current, hold_points)],
    )
    branch = analyze_esw(held, config).cycles[0].branches[0]
    event, = branch.events
    assert branch.first.status is Status.PASS
    assert branch.first.potential_v == pytest.approx(baseline.first.potential_v)
    assert branch.first.confidence_score.score == pytest.approx(baseline.first.confidence_score.score)
    assert event.terminal_dropout is terminal_dropout
    if terminal_dropout:
        assert event.classification is ReactionClass.AMBIGUOUS
        assert branch.sustained.status is Status.REVIEW
        assert branch.sustained.potential_v is branch.sustained.limit is None
        assert branch.sustained.candidate_v == pytest.approx(baseline.sustained.potential_v)
        assert "hold" in branch.sustained.reason
    else:
        assert branch.sustained.status is Status.PASS
        assert branch.sustained.potential_v == pytest.approx(baseline.sustained.potential_v)
        assert event.charge - baseline.events[0].charge == pytest.approx(branch.prepared.raw_corrected[-1])


def test_backtracking_uses_envelope_to_relocate_a_peak_on_the_wall_foot():
    def peak_at_foot(x):
        return wall(x, start=0.71, slope=5.0) + gaussian(x, center=0.718, sigma=0.020, height=0.50)

    data = lsv(peak_at_foot)
    branch = analyze_esw(data).cycles[0].branches[0]
    (event,) = branch.events
    assert event.classification is ReactionClass.OVERLAPPED
    assert branch.sustained.status is Status.REVIEW
    assert event.onset_v < event.wall_onset_candidate_v
    assert branch.sustained.candidate_v == pytest.approx(data.potential_v[0] + 0.71 + 0.1 / 5.0, abs=0.04)


@pytest.mark.parametrize("signal", [
    lambda x: wall(x, start=1.255, slope=10.0),
    lambda x: gaussian(x, center=1.26, sigma=0.062, height=0.85),
])
def test_terminal_cutoff_is_ambiguous(signal):
    result = analyze_esw(lsv(signal))
    branch = result.cycles[0].branches[0]
    assert branch.events[-1].classification is ReactionClass.AMBIGUOUS
    assert branch.sustained.status is Status.REVIEW
    assert branch.sustained.candidate_v is not None
    assert branch.sustained.potential_v is None
    assert branch.sustained.limit is None


def test_background_band_is_interpolated_before_taking_magnitude():
    interval, = background_intervals(np.array([0., .1]), np.array([-2., 2.]), 1.)
    assert interval == pytest.approx((.025, .075))


@pytest.mark.parametrize("direction", list(ScanDirection))
def test_terminal_dropout_withholds_sustained_boundary_but_keeps_first(direction):
    data = lsv(lambda x: np.minimum(wall(x, start=.71, slope=9), .76) - gaussian(
        x, center=1.299, sigma=.003, height=1.), step_v=.001, direction=direction)
    branch = analyze_esw(data).cycles[0].branches[0]
    event, = branch.events
    assert event.terminal_dropout and event.classification is ReactionClass.AMBIGUOUS
    assert branch.first.status is Status.PASS
    assert branch.first.potential_v == pytest.approx(data.potential_v[0] + direction.sign * (.71 + .1 / 9), abs=.001)
    assert branch.sustained.status is Status.REVIEW
    assert branch.sustained.potential_v is branch.sustained.limit is None
    assert "below the recovery level" in branch.sustained.reason


def test_continuous_confirmation_starts_after_short_bridged_precursor():
    data = lsv(lambda x: np.minimum(wall(x, start=.68, slope=10), .78) - gaussian(
        x, center=.718, sigma=.004, height=1.), step_v=.001)
    branch = analyze_esw(data).cycles[0].branches[0]
    event, = branch.events
    first, second = event.threshold_intervals
    assert first.width_v < .03
    assert event.wall_onset_candidate_v == pytest.approx(first.start_v)
    assert branch.first.status is Status.REVIEW and branch.first.candidate_v == pytest.approx(first.start_v)
    assert branch.sustained.status is Status.PASS
    assert branch.sustained.potential_v == branch.sustained.candidate_v == pytest.approx(second.start_v)

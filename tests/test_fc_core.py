"""Stage-one tests for the Fc/Fc⁺ kernel.

Every acquisition used here comes from `tests/fc_simulator.py` and is
**simulated data**. Passing these tests shows that the numerical behaviour is
consistent with the model it was generated from. It is not evidence about any
real electrolyte.
"""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from echem_screening.fc import (
    EvidenceLevel, FcConfig, FcDataset, FcMetadata, FcStatus, FcTrace, analyze_fc_peaks,
    comparability, difference,
)
from echem_screening.fc import peaks as peak_module
from echem_screening.fc.blank import anomaly_flags
from echem_screening.fc.concentration import concentration_evidence, pointwise_regression
from echem_screening.fc.models import BaselineModel, EvidenceState, Severity
from echem_screening.fc.numerics import local_extremum_refinement
from echem_screening.fc.pairing import corrected_peak_potential, make_pairs, ohmic_separation_v
from echem_screening.fc.peaks import _prominence_table, detect_peaks
from echem_screening.fc.prepare import prepare_branch, split_traces
from echem_screening.fc.models import ReverseBaseline
from echem_screening.fc.scanrate import scan_rate_evidence
from echem_screening.fc.scoring import score
from echem_screening.io import IRCompensationStatus
from echem_screening.preprocess import ScanDirection

from .fc_simulator import (
    Electrode, Scan, ferrocene, randles_sevcik_peak, simulate_cv, theoretical_separation_v,
)

ELECTRODE = Electrode(area_cm2=0.0707, reference_electrode="Ag/Ag+")
CONFIG = FcConfig()


def acquisition(concentration_mm: float = 1.0, *, rate: float = 0.050, noise_ma: float = 0.0,
                resistance: float = 0.0, status: IRCompensationStatus = IRCompensationStatus.NONE,
                e0_v: float = 0.0, extra=(), leakage=(0.0, 0.0), k0: float = 1.0) -> object:
    species = () if concentration_mm == 0 else (
        ferrocene(concentration_mm=concentration_mm, e0_v=e0_v, k0_cm_s=k0),
        *extra,
    )
    return simulate_cv(
        species, Scan(start_v=-0.30, vertex_v=0.30, step_v=0.001, scan_rate_v_s=rate), ELECTRODE,
        noise_ma=noise_ma, noise_seed=7, ir_resistance_ohm=resistance, ir_status=status,
        leakage=leakage,
    )


def trace(name: str, concentration: float, *, rate: float = 0.050, formulation: str = "F1",
          preparation: str = "polished", temperature: float = 298.15, **kwargs) -> FcTrace:
    return FcTrace(
        name, acquisition(concentration, rate=rate, **kwargs),
        FcMetadata(sample_id=name, formulation_id=formulation, fc_concentration_mm=concentration,
                   temperature_k=temperature, solvent_id="EC-DMC", dilution_fraction=0.005,
                   electrode_preparation=preparation),
    )


def prepared_for(item: FcTrace):
    metadata = item.metadata.with_defaults(CONFIG.metadata)
    branches, potential, flags, resistance = split_traces(item.data, metadata, CONFIG)
    return branches, potential, flags, resistance, metadata


def _branches(item: FcTrace):
    metadata = item.metadata.with_defaults(CONFIG.metadata)
    branches, potential, _, _ = split_traces(item.data, metadata, CONFIG)
    prepared = {}
    for branch in branches:
        if branch.direction in prepared:
            continue
        prepared[branch.direction] = prepare_branch(branch, metadata, CONFIG, potential=potential)
    return prepared


def metadata_of(item: FcTrace):
    return item.metadata.with_defaults(CONFIG.metadata)


# --------------------------------------------------------------------------- simulator


def test_simulator_matches_randles_sevcik():
    """The generator must reproduce the analytical peak current it is compared against."""
    data = acquisition(1.0)
    branches, potential, _, _, metadata = prepared_for(FcTrace("a", data))
    oxidation = prepare_branch(branches[0], metadata, CONFIG, potential=potential)
    peaks, _ = detect_peaks(oxidation, CONFIG, trace_id="a")
    assert peaks, "the reversible Fc peak must be detected"
    measured = max(peak.corrected_signal for peak in peaks)
    expected = randles_sevcik_peak(ELECTRODE.area_cm2, 1.0, 2e-5, 0.050)
    assert measured == pytest.approx(expected, rel=0.02)


def test_simulator_peak_separation_is_near_theory():
    """A reversible one-electron couple sits close to 2.22 RT/F."""
    data = acquisition(1.0)
    branches, potential, _, _, metadata = prepared_for(FcTrace("a", data))
    anodic, _ = detect_peaks(prepare_branch(branches[0], metadata, CONFIG, potential=potential), CONFIG)
    cathodic, _ = detect_peaks(prepare_branch(branches[1], metadata, CONFIG, potential=potential), CONFIG)
    separation = anodic[0].potential_v - cathodic[0].potential_v
    theory = theoretical_separation_v()
    assert separation == pytest.approx(theory, abs=0.006)
    assert 0.052 <= separation <= 0.064


def test_simulator_half_width_is_the_reference_value():
    data = acquisition(1.0)
    branches, potential, _, _, metadata = prepared_for(FcTrace("a", data))
    peaks, _ = detect_peaks(prepare_branch(branches[0], metadata, CONFIG, potential=potential), CONFIG)
    theory = 2.20 * 8.314462618 * 298.15 / 96485.33212
    assert peaks[0].half_width_v == pytest.approx(theory, rel=0.06)


# --------------------------------------------------------------------------- configuration


def test_level_caps_cannot_reach_pass_from_level_zero():
    settings = CONFIG.scoring
    assert settings.level_caps[0] < settings.pass_threshold
    with pytest.raises(ValueError):
        FcConfig(scoring=type(settings)(level_caps=(0.95, 0.95, 0.95, 1.0)))


def test_weights_must_not_be_all_zero():
    with pytest.raises(ValueError):
        FcConfig(scoring=type(CONFIG.scoring)(weights=type(CONFIG.scoring.weights)(
            concentration=0.0, blank=0.0, pairing=0.0, signal_quality=0.0, repeatability=0.0, scan_rate=0.0)))


def test_config_rejects_unknown_yaml_key(tmp_path):
    from echem_screening.fc import load_fc_config

    path = tmp_path / "fc.yaml"
    path.write_text("not_a_real_key: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_fc_config(path)


def test_config_round_trips_defaults(tmp_path):
    from echem_screening.fc import load_fc_config

    path = tmp_path / "fc.yaml"
    path.write_text("pairing:\n  maximum_separation_v: 0.35\n", encoding="utf-8")
    loaded = load_fc_config(path)
    assert loaded.pairing.maximum_separation_v == pytest.approx(0.35)
    assert loaded.scoring.pass_threshold == CONFIG.scoring.pass_threshold


# --------------------------------------------------------------------------- continuous vertex


def test_continuous_vertex_beats_the_discrete_grid():
    """A coarse grid must still recover a sub-millivolt peak position."""
    fine = acquisition(1.0)
    coarse = simulate_cv((ferrocene(concentration_mm=1.0, e0_v=0.0),),
                         Scan(start_v=-0.30, vertex_v=0.30, step_v=0.005, scan_rate_v_s=0.050), ELECTRODE)
    positions = []
    for data in (fine, coarse):
        branches, potential, _, _, metadata = prepared_for(FcTrace("a", data))
        peaks, _ = detect_peaks(prepare_branch(branches[0], metadata, CONFIG, potential=potential), CONFIG)
        positions.append(peaks[0].potential_v)
    assert abs(positions[0] - positions[1]) < 1.0e-3, "coarse sampling must not move the reported peak"


def test_vertex_reports_a_reason_instead_of_extrapolating():
    x = np.linspace(0.0, 1.0, 11)
    y = 1.0 - (x - 0.5) ** 2
    vertex, signal, r_squared, reason = local_extremum_refinement(
        x, y, 5, float(y[5]), 0.5, top_fraction=0.9, radius_v=0.3,
    )
    assert vertex == pytest.approx(0.5, abs=1e-9)
    assert reason is None
    assert r_squared is not None and r_squared > 0.99


def test_discrete_index_is_kept_alongside_the_vertex():
    branches, potential, _, _, metadata = prepared_for(FcTrace("a", acquisition()))
    peaks, _ = detect_peaks(prepare_branch(branches[0], metadata, CONFIG, potential=potential), CONFIG)
    peak = peaks[0]
    assert peak.discrete_potential_v == pytest.approx(peak.raw_potential_v)
    assert peak.potential_v != peak.discrete_potential_v
    assert peak.source_index >= 0


def test_the_vertex_is_insensitive_to_the_fit_window():
    """A peak position that moves with the fit window is not reportable."""
    branches, potential, _, _, metadata = prepared_for(FcTrace("a", acquisition()))
    peaks, _ = detect_peaks(prepare_branch(branches[0], metadata, CONFIG, potential=potential), CONFIG)
    peak = peaks[0]
    assert peak.position_sensitivity_v is not None
    assert peak.position_sensitivity_v < CONFIG.peaks.maximum_position_sensitivity_v
    assert peak.has_continuous_position


def _prepared_stub(signal):
    """The smallest object the prominence table reads."""
    return SimpleNamespace(signed_signal=np.asarray(signal, dtype=float))


def test_zero_prominence_warning_is_dropped_but_other_warnings_pass(monkeypatch):
    """Only SciPy's zero-prominence warning is swallowed; everything else surfaces.

    SciPy keeps that warning class private, so the suppression matches it by name
    rather than by import. This test pins both halves of that contract, so a
    SciPy release that renames or stops emitting the warning fails here instead
    of silently changing what the analysis reports.
    """
    flat = _prepared_stub([1.0, 1.0, 1.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = _prominence_table(flat, np.array([1]))
    assert table["prominences"][0] == pytest.approx(0.0)
    assert not [item for item in caught if item.category.__name__ == "PeakPropertyWarning"]

    original = peak_module.peak_prominences

    def warns_once(signal, indices):
        if not getattr(warns_once, "done", False):
            warns_once.done = True
            warnings.warn("unrelated measurement problem", RuntimeWarning, stacklevel=2)
        return original(signal, indices)

    monkeypatch.setattr(peak_module, "peak_prominences", warns_once)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning, match="unrelated measurement problem"):
            _prominence_table(flat, np.array([1]))
        table = _prominence_table(flat, np.array([1]))
    assert table["prominences"][0] == pytest.approx(0.0)


# --------------------------------------------------------------------------- reverse baseline


def test_reverse_baseline_uses_a_decay_model():
    branches, potential, _, _, metadata = prepared_for(FcTrace("a", acquisition()))
    prepared = prepare_branch(branches[1], metadata, CONFIG, potential=potential)
    assert prepared.reverse_baseline is not None
    assert prepared.reverse_baseline.model in (BaselineModel.COTTRELL, BaselineModel.EXPONENTIAL)
    assert prepared.reverse_baseline.r_squared is not None
    assert prepared.reverse_baseline.r_squared > 0.9


def test_forward_branch_uses_a_straight_line():
    branches, potential, _, _, metadata = prepared_for(FcTrace("a", acquisition()))
    prepared = prepare_branch(branches[0], metadata, CONFIG, potential=potential)
    assert prepared.baseline_model is BaselineModel.LINEAR
    assert prepared.background is not None


def test_the_diffusion_tail_baseline_beats_a_straight_line():
    """Regression guard for the design decision.

    The switched branch carries the diffusive tail of the preceding oxidation.
    Fitting a straight line through the same window and extrapolating it under
    the reverse peak misestimates that peak current, while the decay model
    recovers it. A linear baseline is therefore not used for the reverse scan.
    """
    branches, potential, _, _, metadata = prepared_for(FcTrace("a", acquisition()))
    prepared = prepare_branch(branches[1], metadata, CONFIG, potential=potential)
    tail = prepared.reverse_baseline
    assert isinstance(tail, ReverseBaseline)
    assert tail.model in (BaselineModel.COTTRELL, BaselineModel.EXPONENTIAL)

    tau = prepared.time_s - prepared.time_s[0]
    start_s, stop_s = tail.fit_span
    window = (tau > 0) & (tau <= stop_s)
    assert np.count_nonzero(window) >= 20
    line = np.polyfit(tau[window], prepared.smoothed[window], 1)

    decay_error = abs(float(np.max(-(prepared.smoothed - tail.predict_seconds(tau)))) / 0.2677 - 1.0)
    line_error = abs(float(np.max(-(prepared.smoothed - np.polyval(line, tau)))) / 0.2677 - 1.0)
    assert decay_error < 0.02, "the decay baseline must recover the reverse peak current"
    assert line_error > 2.0 * decay_error, "a straight line must be visibly worse under the reverse peak"


def test_the_baseline_fit_span_is_reported_in_seconds():
    """`fit_span` must not mix a potential coordinate into a time field."""
    branches, potential, _, _, metadata = prepared_for(FcTrace("a", acquisition()))
    prepared = prepare_branch(branches[1], metadata, CONFIG, potential=potential)
    start_s, stop_s = prepared.reverse_baseline.fit_span
    assert 0.0 <= start_s < stop_s
    assert stop_s < float(prepared.time_s[-1])


def test_the_two_baseline_models_are_compared_not_chosen_blindly():
    """The fallback model is fitted too, so a model-sensitive tail is visible."""
    branches, potential, _, _, metadata = prepared_for(FcTrace("a", acquisition()))
    prepared = prepare_branch(branches[1], metadata, CONFIG, potential=potential)
    tail = prepared.reverse_baseline
    assert tail.alternatives, "the alternative model must be recorded"
    alternative = next(item for item in tail.alternatives if ":" in item and not item.isupper())
    value = float(alternative.split(":", 1)[1])
    peak = float(np.max(np.abs(prepared.signed_signal)))
    assert abs(value - tail.baseline_at_peak) < 0.10 * peak, (
        "on clean data the two decay models must agree; a disagreement is reported as BASELINE_MODEL_SENSITIVE"
    )


def test_reverse_peak_current_ratio_is_near_one():
    branches, potential, _, _, metadata = prepared_for(FcTrace("a", acquisition()))
    anodic, _ = detect_peaks(prepare_branch(branches[0], metadata, CONFIG, potential=potential), CONFIG)
    cathodic, _ = detect_peaks(prepare_branch(branches[1], metadata, CONFIG, potential=potential), CONFIG)
    ratio = abs(anodic[0].corrected_current / cathodic[0].corrected_current)
    assert ratio == pytest.approx(1.0, abs=0.06)


# --------------------------------------------------------------------------- iR gate


def test_ir_correction_is_applied_only_when_none():
    raw = acquisition(1.0, resistance=500.0, status=IRCompensationStatus.NONE)
    applied = acquisition(1.0, resistance=500.0, status=IRCompensationStatus.APPLIED)
    unknown = acquisition(1.0, resistance=500.0, status=IRCompensationStatus.UNKNOWN)

    def separation(data):
        branches, potential, flags, resistance, metadata = prepared_for(FcTrace("a", data))
        assert resistance is None or resistance == pytest.approx(500.0)
        from echem_screening.fc.pairing import make_pairs
        anodic, _ = detect_peaks(prepare_branch(branches[0], metadata, CONFIG, potential=potential), CONFIG)
        cathodic, _ = detect_peaks(prepare_branch(branches[1], metadata, CONFIG, potential=potential), CONFIG)
        pairs, _ = make_pairs(anodic, cathodic, level=EvidenceLevel.SINGLE_CURVE,
                              resistance_ohm=resistance, temperature_k=298.15, config=CONFIG)
        return pairs[0], [flag.code for flag in flags]

    pair_raw, flags_raw = separation(raw)
    pair_applied, flags_applied = separation(applied)
    pair_unknown, flags_unknown = separation(unknown)
    assert pair_raw.delta_ep_corr_v is not None
    assert abs(pair_raw.delta_ep_corr_v) < abs(pair_raw.delta_ep_raw_v)
    assert pair_raw.delta_ep_corr_v == pytest.approx(
        pair_raw.delta_ep_raw_v - ohmic_separation_v(
            pair_raw.anodic.corrected_current_a, pair_raw.cathodic.corrected_current_a, 500.0), abs=1e-12)
    assert pair_applied.delta_ep_corr_v is None
    assert "IR_ALREADY_COMPENSATED" in flags_applied
    assert pair_unknown.delta_ep_corr_v is None
    assert "IR_COMPENSATION_UNCERTAIN" in flags_unknown


def test_corrected_potential_follows_the_reported_scale():
    peak = type("P", (), {"potential_v": 0.1, "corrected_current_a": 1e-4})()
    assert corrected_peak_potential(peak, None) == pytest.approx(0.1)
    assert corrected_peak_potential(peak, 1_000.0) == pytest.approx(0.1 - 0.1)


# --------------------------------------------------------------------------- comparability


def _branches(item: FcTrace):
    branches, potential, _, _, metadata = prepared_for(item)
    prepared = {}
    for branch in branches:
        if branch.direction in prepared:
            continue
        prepared[branch.direction] = prepare_branch(branch, metadata, CONFIG, potential=potential)
    return prepared


def metadata_of(item: FcTrace):
    return item.metadata.with_defaults(CONFIG.metadata)


def test_comparability_passes_for_matched_acquisitions():
    spiked, blank = trace("s", 1.0), trace("b", 0.0)
    result = comparability(
        _branches(spiked)[ScanDirection.OXIDATION], _branches(blank)[ScanDirection.OXIDATION],
        spiked.fc, blank.fc, "s", "b", CONFIG,
    )
    assert result.comparable
    assert set(result.comparable_fields) == {
        "formulation", "reference", "electrode", "scan_rate", "temperature", "window", "cycle", "history",
        "composition",
    }


@pytest.mark.parametrize("field", [
    "formulation", "reference", "electrode", "scan_rate", "temperature", "window", "cycle", "history", "composition",
])
def test_each_comparability_condition_can_fail(field):
    """All nine conditions are independently load-bearing."""
    spiked, blank = trace("s", 1.0), trace("b", 0.0)
    spiked_branch = _branches(spiked)[ScanDirection.OXIDATION]
    blank_branch = _branches(blank)[ScanDirection.OXIDATION]
    spiked_meta, blank_meta = spiked.fc, blank.fc
    if field == "formulation":
        blank_meta = FcMetadata(formulation_id="F2", fc_concentration_mm=0.0, temperature_k=298.15,
                                solvent_id="EC-DMC", dilution_fraction=0.005, electrode_preparation="polished")
    elif field == "reference":
        from dataclasses import replace
        blank = replace(blank, data=replace(blank.data, metadata=replace(
            blank.data.metadata, reference_electrode="Other")))
        blank_branch = _branches(blank)[ScanDirection.OXIDATION]
    elif field == "electrode":
        blank_meta = FcMetadata(formulation_id="F1", fc_concentration_mm=0.0, temperature_k=298.15,
                                solvent_id="EC-DMC", dilution_fraction=0.005, electrode_preparation="rough")
    elif field == "scan_rate":
        blank = trace("b", 0.0, rate=0.100)
        blank_branch = _branches(blank)[ScanDirection.OXIDATION]
    elif field == "temperature":
        blank_meta = FcMetadata(formulation_id="F1", fc_concentration_mm=0.0, temperature_k=310.0,
                                solvent_id="EC-DMC", dilution_fraction=0.005, electrode_preparation="polished")
    elif field == "window":
        # A blank measured over a narrower potential window.
        blank = FcTrace("b", simulate_cv(
            (), Scan(start_v=-0.20, vertex_v=0.20, step_v=0.001, scan_rate_v_s=0.050), ELECTRODE), blank.fc)
        blank_branch = _branches(blank)[ScanDirection.OXIDATION]
    elif field == "cycle":
        blank_branch = type(blank_branch)(
            **{**{name: getattr(blank_branch, name) for name in blank_branch.__slots__},
               "raw": type(blank_branch.raw)(
                   **{**{name: getattr(blank_branch.raw, name) for name in blank_branch.raw.__slots__},
                      "cycle": 99})})
    elif field == "history":
        blank_branch = type(blank_branch)(
            **{**{name: getattr(blank_branch, name) for name in blank_branch.__slots__},
               "raw": type(blank_branch.raw)(
                   **{**{name: getattr(blank_branch.raw, name) for name in blank_branch.raw.__slots__},
                      "index_in_cycle": 1})})
    elif field == "composition":
        blank_meta = FcMetadata(formulation_id="F1", fc_concentration_mm=0.0, temperature_k=298.15,
                                solvent_id="DMC", dilution_fraction=0.005, electrode_preparation="polished")
    result = comparability(spiked_branch, blank_branch, spiked_meta, blank_meta, "s", "b", CONFIG)
    assert not result.comparable
    assert field in result.failed_fields


def test_incomparable_blank_blocks_subtraction():
    spiked, blank = trace("s", 1.0), trace("b", 0.0)
    spiked_branch = _branches(spiked)[ScanDirection.OXIDATION]
    blank_branch = _branches(blank)[ScanDirection.OXIDATION]
    other = FcMetadata(formulation_id="F2", fc_concentration_mm=0.0, temperature_k=298.15,
                       solvent_id="EC-DMC", dilution_fraction=0.005, electrode_preparation="polished")
    comparison = comparability(spiked_branch, blank_branch, spiked.fc, other, "s", "b", CONFIG)
    result = difference({ScanDirection.OXIDATION: spiked_branch}, {ScanDirection.OXIDATION: blank_branch},
                        comparison, CONFIG)
    assert result.oxidation is None
    assert any(flag.code == "BLANK_NOT_COMPARABLE" for flag in comparison.flags)


def test_difference_recovers_the_fc_current():
    spiked, blank = trace("s", 1.0), trace("b", 0.0)
    spiked_branches, blank_branches = _branches(spiked), _branches(blank)
    comparison = comparability(
        spiked_branches[ScanDirection.OXIDATION], blank_branches[ScanDirection.OXIDATION],
        spiked.fc, blank.fc, "s", "b", CONFIG,
    )
    result = difference(spiked_branches, blank_branches, comparison, CONFIG)
    assert result.oxidation is not None
    assert float(np.max(result.oxidation)) == pytest.approx(0.2677, rel=0.05)
    assert result.reduction is not None and result.reduction.size > 100


# --------------------------------------------------------------------------- anomalies


def test_background_shift_is_detected():
    spiked = trace("s", 1.0, leakage=(0.0, 0.0))
    blank = trace("b", 0.0, leakage=(0.12, 0.0))
    spiked_branches, blank_branches = _branches(spiked), _branches(blank)
    comparison = comparability(
        spiked_branches[ScanDirection.OXIDATION], blank_branches[ScanDirection.OXIDATION],
        spiked.fc, blank.fc, "s", "b", CONFIG,
    )
    result = difference(spiked_branches, blank_branches, comparison, CONFIG)
    flags = anomaly_flags(spiked_branches, blank_branches, result, CONFIG)
    assert any(flag.code == "BLANK_BACKGROUND_SHIFT" for flag in flags)


def test_a_pre_peak_offset_in_the_difference_is_reported():
    """The rule under test: an offset before the peak means the backgrounds differ.

    Each trace carries its own baseline, so a constant cell offset cancels in
    the subtraction. What survives is a background that did not match in shape,
    and that is exactly what this rule looks for.
    """
    from dataclasses import replace

    spiked, blank = trace("s", 1.0), trace("b", 0.0)
    spiked_branches, blank_branches = _branches(spiked), _branches(blank)
    comparison = comparability(
        spiked_branches[ScanDirection.OXIDATION], blank_branches[ScanDirection.OXIDATION],
        spiked.fc, blank.fc, "s", "b", CONFIG,
    )
    clean = difference(spiked_branches, blank_branches, comparison, CONFIG)
    assert not any(flag.code == "DIFFERENCE_BASELINE_TILT" for flag in
                   anomaly_flags(spiked_branches, blank_branches, clean, CONFIG))
    shifted = replace(clean, oxidation=clean.oxidation - 0.15)
    codes = {flag.code for flag in anomaly_flags(spiked_branches, blank_branches, shifted, CONFIG)}
    assert "DIFFERENCE_BASELINE_TILT" in codes


def test_reference_drift_requires_an_independent_bound():
    spiked, blank = trace("s", 1.0), trace("b", 0.0)
    branches = _branches(spiked)[ScanDirection.OXIDATION]
    quiet = comparability(branches, _branches(blank)[ScanDirection.OXIDATION], spiked.fc, blank.fc,
                          "s", "b", CONFIG)
    assert quiet.reference_shift_v is None

    from dataclasses import replace
    drifting = replace(spiked, reference_drift_bound_v=0.050)
    flags = comparability(branches, _branches(blank)[ScanDirection.OXIDATION], drifting.fc, blank.fc,
                          "s", "b", CONFIG, spiked_drift_bound_v=0.050).flags
    assert any(flag.code == "REFERENCE_DRIFT" for flag in flags)


def test_coupled_reaction_is_detected_when_directions_disagree():
    spiked = trace("s", 1.0)
    blank = trace("b", 0.0)
    spiked_branches, blank_branches = _branches(spiked), _branches(blank)
    comparison = comparability(
        spiked_branches[ScanDirection.OXIDATION], blank_branches[ScanDirection.OXIDATION],
        spiked.fc, blank.fc, "s", "b", CONFIG,
    )
    result = difference(spiked_branches, blank_branches, comparison, CONFIG)
    # Shrink the reduction difference to emulate an unbalanced coupled reaction.
    from dataclasses import replace
    unbalanced = replace(result, reduction=result.reduction * 0.05)
    flags = anomaly_flags(spiked_branches, blank_branches, unbalanced, CONFIG)
    assert any(flag.code == "FC_COUPLED_REACTION_POSSIBLE" for flag in flags)


def test_nonphysical_difference_is_rejected():
    spiked, blank = trace("s", 1.0), trace("b", 0.0)
    spiked_branches, blank_branches = _branches(spiked), _branches(blank)
    comparison = comparability(
        spiked_branches[ScanDirection.OXIDATION], blank_branches[ScanDirection.OXIDATION],
        spiked.fc, blank.fc, "s", "b", CONFIG,
    )
    result = difference(spiked_branches, blank_branches, comparison, CONFIG)
    from dataclasses import replace
    blown = replace(result, oxidation=result.oxidation * 1e6)
    flags = anomaly_flags(spiked_branches, blank_branches, blown, CONFIG)
    assert any(flag.code == "DIFFERENCE_NONPHYSICAL" for flag in flags)


def test_a_broadband_difference_is_flagged_as_an_artifact():
    """Structure that is not a peak means the subtraction did not remove the background."""
    spiked, blank = trace("s", 1.0), trace("b", 0.0)
    spiked_branches, blank_branches = _branches(spiked), _branches(blank)
    comparison = comparability(
        spiked_branches[ScanDirection.OXIDATION], blank_branches[ScanDirection.OXIDATION],
        spiked.fc, blank.fc, "s", "b", CONFIG,
    )
    result = difference(spiked_branches, blank_branches, comparison, CONFIG)
    from dataclasses import replace
    # A square wave has a standard deviation equal to its amplitude, which is
    # what a difference dominated by broadband structure looks like.
    square = np.where(np.arange(result.oxidation.size) % 2 == 0, 0.10, -0.10)
    flagged = replace(result, oxidation=square)
    flags = anomaly_flags(spiked_branches, blank_branches, flagged, CONFIG)
    assert any(flag.code == "DIFFERENCE_ARTIFACT" for flag in flags)


def test_a_feature_that_moved_between_the_acquisitions_is_reported():
    """A blank reaction must sit at the same potential in both acquisitions."""
    from tests.fc_simulator import Species

    impurity = Species(e0_v=0.10, concentration_mm=0.5, diffusion_cm2_s=2.0e-5, k0_cm_s=1.0)
    moved = Species(e0_v=0.16, concentration_mm=0.5, diffusion_cm2_s=2.0e-5, k0_cm_s=1.0)
    spiked = FcTrace("s", simulate_cv(
        (ferrocene(concentration_mm=1.0), moved),
        Scan(start_v=-0.30, vertex_v=0.30, step_v=0.001, scan_rate_v_s=0.050), ELECTRODE,
    ), FcMetadata(formulation_id="F1", fc_concentration_mm=1.0, temperature_k=298.15, solvent_id="EC-DMC",
                  dilution_fraction=0.005, electrode_preparation="polished"))
    blank = FcTrace("b", simulate_cv(
        (impurity,), Scan(start_v=-0.30, vertex_v=0.30, step_v=0.001, scan_rate_v_s=0.050), ELECTRODE,
    ), FcMetadata(formulation_id="F1", fc_concentration_mm=0.0, temperature_k=298.15, solvent_id="EC-DMC",
                  dilution_fraction=0.005, electrode_preparation="polished"))
    spiked_branches, blank_branches = _branches(spiked), _branches(blank)
    comparison = comparability(
        spiked_branches[ScanDirection.OXIDATION], blank_branches[ScanDirection.OXIDATION],
        spiked.fc, blank.fc, "s", "b", CONFIG,
    )
    result = difference(spiked_branches, blank_branches, comparison, CONFIG)
    flags = anomaly_flags(spiked_branches, blank_branches, result, CONFIG)
    assert any(flag.code == "BLANK_PEAK_SHIFT" for flag in flags), [flag.code for flag in flags]


# --------------------------------------------------------------------------- pairing


def test_pairing_records_the_ratio_definition_and_errors():
    branches, potential, _, _, metadata = prepared_for(FcTrace("a", acquisition()))
    anodic, _ = detect_peaks(prepare_branch(branches[0], metadata, CONFIG, potential=potential), CONFIG)
    cathodic, _ = detect_peaks(prepare_branch(branches[1], metadata, CONFIG, potential=potential), CONFIG)
    pairs, _ = make_pairs(anodic, cathodic, level=EvidenceLevel.SINGLE_CURVE, resistance_ohm=None,
                          temperature_k=298.15, config=CONFIG)
    assert pairs
    pair = pairs[0]
    assert pair.current_ratio == pytest.approx(abs(pair.cathodic.corrected_current / pair.anodic.corrected_current))
    assert not any(flag.severity.value == "ERROR" for flag in pair.flags)
    assert pair.midpoint_raw_v == pytest.approx((pair.anodic.potential_v + pair.cathodic.potential_v) / 2)


def test_swapped_peak_order_is_an_error():
    branches, potential, _, _, metadata = prepared_for(FcTrace("a", acquisition()))
    anodic, _ = detect_peaks(prepare_branch(branches[0], metadata, CONFIG, potential=potential), CONFIG)
    cathodic, _ = detect_peaks(prepare_branch(branches[1], metadata, CONFIG, potential=potential), CONFIG)
    pairs, _ = make_pairs(cathodic, anodic, level=EvidenceLevel.SINGLE_CURVE, resistance_ohm=None,
                          temperature_k=298.15, config=CONFIG)
    assert pairs, "a negative separation is kept for review rather than silently dropped"
    assert any(flag.code == "FC_NONPOSITIVE_PEAK_SEPARATION" for flag in pairs[0].flags)


# --------------------------------------------------------------------------- concentration


def test_three_levels_support_a_linear_response():
    evidence = concentration_evidence((0.5, 1.0, 2.0), (0.134, 0.268, 0.535),
                                      direction=ScanDirection.OXIDATION, config=CONFIG)
    assert evidence.state is EvidenceState.SUPPORTED
    assert evidence.r_squared == pytest.approx(1.0, abs=1e-4)
    assert evidence.slope == pytest.approx(0.267, rel=0.02)


def test_two_levels_are_never_sufficient_evidence():
    evidence = concentration_evidence((0.5, 1.0), (0.134, 0.268),
                                      direction=ScanDirection.OXIDATION, config=CONFIG)
    assert evidence.state is EvidenceState.UNUSABLE
    assert evidence.r_squared == pytest.approx(1.0, abs=1e-6)
    assert "levels" in evidence.reason


def test_non_linear_response_is_contradicted():
    evidence = concentration_evidence((0.5, 1.0, 2.0), (0.134, 0.40, 0.30),
                                      direction=ScanDirection.OXIDATION, config=CONFIG)
    assert evidence.state is EvidenceState.CONTRADICTED


def test_concentration_series_across_scan_rates_is_linear():
    """Mixing rates into one concentration fit would fake curvature."""
    dataset = FcDataset("F1", (
        trace("c05", 0.5), trace("c10", 1.0), trace("c20", 2.0),
        trace("c10r", 1.0, rate=0.100),
    ))
    result = analyze_fc_peaks(dataset, CONFIG)
    anodic = result.concentration_fit_results[0]
    assert anodic.r_squared is not None and anodic.r_squared > 0.99


def test_pointwise_regression_finds_the_response_peak():
    levels = []
    for concentration in (0.5, 1.0, 2.0):
        item = trace(f"c{concentration}", concentration)
        branches, potential, _, _, metadata = prepared_for(item)
        prepared = prepare_branch(branches[0], metadata, CONFIG, potential=potential)
        levels.append((concentration, prepared))
    response = pointwise_regression(tuple(levels), CONFIG, direction=ScanDirection.OXIDATION)
    assert response is not None
    assert response.state is EvidenceState.SUPPORTED
    assert any(abs(potential - 0.030) < 0.01 for potential in response.peak_potentials_v)


# --------------------------------------------------------------------------- scan rate


def test_scan_rate_exponent_is_diffusion_controlled():
    rates = (0.010, 0.025, 0.050, 0.100)
    currents = tuple(0.268 * (rate / 0.050) ** 0.5 for rate in rates)
    evidence = scan_rate_evidence(rates, currents, CONFIG)
    assert evidence.state is EvidenceState.SUPPORTED
    assert evidence.exponent == pytest.approx(0.5, abs=0.01)
    assert evidence.control.value == "diffusion"


def test_scan_rate_needs_enough_rates():
    evidence = scan_rate_evidence((0.010, 0.100), (0.12, 0.38), CONFIG)
    assert evidence.state is EvidenceState.UNUSABLE
    assert "scan rates" in evidence.reason


def test_surface_control_is_distinguished():
    rates = (0.010, 0.025, 0.050, 0.100)
    currents = tuple(0.268 * (rate / 0.050) for rate in rates)
    evidence = scan_rate_evidence(rates, currents, CONFIG)
    assert evidence.control.value == "surface"


# --------------------------------------------------------------------------- scoring


def test_missing_evidence_is_not_redistributed():
    """A Level 0 sample cannot reach a high score even with perfect other terms."""
    from echem_screening.fc.scoring import score as compute

    supported = (EvidenceState.SUPPORTED, 1.0, None)
    missing = (EvidenceState.NOT_PROVIDED, None, "not measured")
    breakdown = compute(
        concentration=missing, blank=missing, pairing=supported, signal_quality=supported,
        repeatability=supported, scan_rate=missing, level=EvidenceLevel.SINGLE_CURVE, config=CONFIG,
    )
    assert breakdown.raw_score == pytest.approx(0.35, abs=1e-9)
    assert breakdown.score <= CONFIG.scoring.level_caps[0]


def test_level_caps_bound_the_score():
    from echem_screening.fc.scoring import score as compute

    supported = (EvidenceState.SUPPORTED, 1.0, None)
    for level, cap in zip(EvidenceLevel, CONFIG.scoring.level_caps):
        breakdown = compute(
            concentration=supported, blank=supported, pairing=supported, signal_quality=supported,
            repeatability=supported, scan_rate=supported, level=level, config=CONFIG,
        )
        assert breakdown.score == pytest.approx(cap, abs=1e-9)


def test_close_candidates_reduce_the_score():
    from echem_screening.fc.scoring import score as compute

    supported = (EvidenceState.SUPPORTED, 1.0, None)
    wide = compute(
        concentration=supported, blank=supported, pairing=supported, signal_quality=supported,
        repeatability=supported, scan_rate=supported, level=EvidenceLevel.CONCENTRATION_AND_SCAN_RATE,
        config=CONFIG, gap_v=0.30,
    )
    narrow = compute(
        concentration=supported, blank=supported, pairing=supported, signal_quality=supported,
        repeatability=supported, scan_rate=supported, level=EvidenceLevel.CONCENTRATION_AND_SCAN_RATE,
        config=CONFIG, gap_v=0.01,
    )
    assert narrow.score < wide.score
    assert narrow.deductions


# --------------------------------------------------------------------------- end to end


def two_couples(*, second_mm: float, second_shift_v: float):
    """One Fc candidate plus a second reversible couple at a different potential."""
    from tests.fc_simulator import Species

    species = (
        ferrocene(concentration_mm=1.0, e0_v=-0.05),
        Species(e0_v=-0.05 + second_shift_v, concentration_mm=second_mm,
                diffusion_cm2_s=2.0e-5, k0_cm_s=1.0),
    )
    data = simulate_cv(species, Scan(start_v=-0.30, vertex_v=0.30, step_v=0.001, scan_rate_v_s=0.050),
                       ELECTRODE)
    return FcTrace("two", data, FcMetadata(
        formulation_id="F1", fc_concentration_mm=1.0, temperature_k=298.15, solvent_id="EC-DMC",
        dilution_fraction=0.005, electrode_preparation="polished",
    ))


def test_the_largest_pair_is_not_assumed_to_be_fc():
    """A bigger peak elsewhere must not win by size alone.

    Both couples are equally reversible in this simulation, so the acquisition
    carries no evidence that separates them. The correct behaviour is to report
    every candidate and refuse a confident attribution, not to crown the largest
    pair as Fc.
    """
    item = two_couples(second_mm=2.0, second_shift_v=0.20)
    result = analyze_fc_peaks(FcDataset("F1", (item,)), CONFIG)
    assert result.status is FcStatus.AMBIGUOUS
    assert result.e_half_v is None
    assert len(result.all_candidates) >= 2
    assert len(result.candidate_scores) == len(result.all_candidates)
    currents = [abs(pair.anodic.corrected_current) for pair in result.all_candidates]
    assert max(currents) > 1.5 * min(currents), "the fixture must contain peaks of clearly different size"


def test_structurally_invalid_pairs_are_reported_but_cannot_win():
    item = two_couples(second_mm=1.0, second_shift_v=0.20)
    result = analyze_fc_peaks(FcDataset("F1", (item,)), CONFIG)
    scores = result.candidate_scores
    assert scores
    invalid = [
        candidate for candidate in scores
        if any(flag.severity is Severity.ERROR for flag in candidate.pair.flags)
    ]
    if invalid:
        first_invalid = min(item.rank for item in invalid)
        assert first_invalid > max(
            candidate.rank for candidate in scores
            if not any(flag.severity is Severity.ERROR for flag in candidate.pair.flags)
        ), "a structurally invalid pair must rank below every valid one"


def test_a_dataset_without_a_spiked_trace_is_a_data_error():
    result = analyze_fc_peaks(FcDataset("F1", (trace("b", 0.0),)), CONFIG)
    assert result.status is FcStatus.DATA_ERROR
    assert result.confidence_score is None


def test_all_blank_is_not_silently_reinterpreted():
    """A blank-only dataset must not be reported as a passing Fc sample."""
    result = analyze_fc_peaks(FcDataset("F1", (trace("b", 0.0), trace("b2", 0.0))), CONFIG)
    assert result.status is FcStatus.DATA_ERROR
    assert result.e_half_v is None


def test_single_curve_cannot_pass():
    result = analyze_fc_peaks(FcDataset("F1", (trace("a", 1.0),)), CONFIG)
    assert result.status is not FcStatus.PASS
    assert result.e_half_v is None
    assert result.e_mid_candidate_v is not None
    assert result.confidence_score is not None
    assert result.confidence_score <= CONFIG.scoring.level_caps[0]
    assert result.recommended_action is not None
    assert result.recommended_action.action == "ACQUIRE_BLANK"


def test_full_evidence_reaches_pass_with_a_trustworthy_midpoint():
    rates = tuple(trace(f"r{int(rate * 1000)}", 1.0, rate=rate) for rate in (0.010, 0.025, 0.050, 0.100))
    dataset = FcDataset("F1", (*rates, trace("z", 0.0), trace("h", 0.5), trace("d", 2.0)))
    result = analyze_fc_peaks(dataset, CONFIG)
    assert result.status is FcStatus.PASS
    assert result.e_half_v is not None
    assert abs(result.e_half_v) < 0.003
    assert result.confidence_score >= CONFIG.scoring.pass_threshold
    assert result.recommended_action.action == "COMPLETE"


def full_evidence_dataset(calibration=None) -> FcDataset:
    rates = tuple(trace(f"r{int(rate * 1000)}", 1.0, rate=rate) for rate in (0.010, 0.025, 0.050, 0.100))
    return FcDataset(
        "F1", (*rates, trace("z", 0.0), trace("h", 0.5), trace("d", 2.0)),
        reference_calibration=calibration,
    )


def test_a_calibration_places_the_midpoint_on_the_lithium_scale():
    from echem_screening.fc.models import ReferenceCalibration

    calibration = ReferenceCalibration("Ag/Ag+", 3.24, 0.05)
    result = analyze_fc_peaks(full_evidence_dataset(calibration), CONFIG)
    assert result.status is FcStatus.PASS
    assert result.e_li_vs_fc_v is not None
    assert result.e_li_vs_fc_v == pytest.approx(result.e_half_v + 3.24, abs=1e-12)
    assert result.li_referenced_calibration_uncertainty_v == pytest.approx(0.05)
    assert result.uncertainty.reference_calibration_v == pytest.approx(0.05)
    assert result.uncertainty.combined() is not None


def test_without_a_calibration_the_lithium_value_is_withheld():
    """A released midpoint against another reference is not a lithium value."""
    result = analyze_fc_peaks(full_evidence_dataset(), CONFIG)
    assert result.status is FcStatus.PASS
    assert result.e_half_v is not None
    assert result.e_li_vs_fc_v is None
    assert result.li_referenced_calibration_uncertainty_v is None
    codes = {flag.code for flag in result.flags}
    assert "FC_LI_REFERENCE_UNAVAILABLE" in codes
    assert result.uncertainty.reference_calibration_v is None


def test_blank_only_reaches_provisional():
    result = analyze_fc_peaks(FcDataset("F1", (trace("b", 0.0), trace("a", 1.0))), CONFIG)
    assert result.status is FcStatus.PROVISIONAL
    assert result.e_half_v is None
    assert result.e_mid_candidate_v is not None
    assert result.recommended_action.action == "ADDITIONAL_SCAN_RATE_SERIES"


def test_a_single_curve_asks_for_a_blank_first():
    result = analyze_fc_peaks(FcDataset("F1", (trace("a", 1.0),)), CONFIG)
    assert result.recommended_action.action == "ACQUIRE_BLANK"
    assert result.recommended_action.priority >= 1


def test_current_mode_does_not_need_an_electrode_area():
    """The signal scale is a documented choice, not a silent assumption."""
    from echem_screening.fc import CurrentMode, FcTrace

    data = simulate_cv((ferrocene(concentration_mm=1.0),),
                       Scan(start_v=-0.30, vertex_v=0.30, step_v=0.001, scan_rate_v_s=0.050), ELECTRODE)
    data = type(data)(data.time_s, data.potential_v, data.current_a, data.cycle,
                      type(data.metadata)(scan_rate_v_s=0.050, electrode_area_cm2=None,
                                          reference_electrode="Ag/Ag+"))
    item = FcTrace("a", data, FcMetadata(formulation_id="F1", fc_concentration_mm=1.0, temperature_k=298.15,
                                         solvent_id="EC-DMC", dilution_fraction=0.005,
                                         electrode_preparation="polished"))
    result = analyze_fc_peaks(FcDataset("F1", (item,)), FcConfig(mode=CurrentMode.CURRENT))
    assert result.status is not FcStatus.DATA_ERROR
    assert result.i_pa is not None
    assert abs(result.i_pa) < 30.0, "current mode reports milliamperes, not a density"


def test_density_mode_without_an_area_is_a_data_error():
    data = simulate_cv((ferrocene(concentration_mm=1.0),),
                       Scan(start_v=-0.30, vertex_v=0.30, step_v=0.001, scan_rate_v_s=0.050), ELECTRODE)
    data = type(data)(data.time_s, data.potential_v, data.current_a, data.cycle,
                      type(data.metadata)(scan_rate_v_s=0.050, electrode_area_cm2=None,
                                          reference_electrode="Ag/Ag+"))
    item = FcTrace("a", data, FcMetadata(formulation_id="F1", fc_concentration_mm=1.0, temperature_k=298.15,
                                         solvent_id="EC-DMC", dilution_fraction=0.005,
                                         electrode_preparation="polished"))
    result = analyze_fc_peaks(FcDataset("F1", (item,)), CONFIG)
    assert result.status is FcStatus.DATA_ERROR
    assert any(flag.code == "INVALID_DATA" for flag in result.flags)
    assert any("area" in warning.lower() for warning in result.warnings)


def test_no_fc_signal_fails_cleanly():
    result = analyze_fc_peaks(FcDataset("F1", (trace("a", 0.0),)), CONFIG)
    assert result.status in (FcStatus.FAIL, FcStatus.DATA_ERROR)
    assert result.e_half_v is None


def test_missing_reference_is_reported():
    from dataclasses import replace
    item = trace("a", 1.0)
    item = FcTrace("a", replace(item.data, metadata=replace(item.data.metadata, reference_electrode=None)),
                   item.fc)
    result = analyze_fc_peaks(FcDataset("F1", (item,)), CONFIG)
    assert result.status is not FcStatus.PASS
    assert any("reference" in warning.lower() for warning in result.warnings)


def test_evidence_level_tracks_the_available_evidence():
    assert FcDataset("F1", (trace("a", 1.0),)).evidence_level() is EvidenceLevel.SINGLE_CURVE
    assert FcDataset("F1", (trace("b", 0.0), trace("a", 1.0))).evidence_level() is EvidenceLevel.WITH_BLANK
    assert FcDataset("F1", (trace("a", 0.5), trace("b", 1.0))).evidence_level() is EvidenceLevel.CONCENTRATION_SERIES
    level3 = FcDataset("F1", (trace("b", 0.0), trace("a", 0.5), trace("c", 1.0), trace("d", 1.0, rate=0.1)))
    assert level3.evidence_level() is EvidenceLevel.CONCENTRATION_AND_SCAN_RATE


def test_noise_does_not_change_the_midpoint():
    clean = analyze_fc_peaks(FcDataset("F1", (trace("a", 1.0),)), CONFIG)
    noisy = analyze_fc_peaks(FcDataset("F1", (trace("a", 1.0, noise_ma=0.002),)), CONFIG)
    assert clean.e_mid_candidate_v is not None and noisy.e_mid_candidate_v is not None
    assert abs(clean.e_mid_candidate_v - noisy.e_mid_candidate_v) < 1.5e-3


def test_result_exposes_the_documented_fields():
    result = analyze_fc_peaks(FcDataset("F1", (trace("a", 1.0),), sample_id="S1"), CONFIG)
    for name in ("sample_id", "formulation_id", "e_pa_v", "e_pc_v", "delta_ep_v", "e_mid_candidate_v",
                 "current_ratio", "confidence_score", "evidence_level", "status", "warnings",
                 "uncertainty", "reference_electrode", "recommended_action", "analysis_config"):
        assert hasattr(result, name), name
    assert result.uncertainty.status in {"partial", "unavailable"}
    assert result.sample_id == "S1"


def test_recommendation_is_machine_readable():
    result = analyze_fc_peaks(FcDataset("F1", (trace("a", 1.0),)), CONFIG)
    payload = result.recommended_action.as_dict()
    assert set(payload) >= {"action", "priority", "source_module", "reason"}
    assert payload["source_module"] == "fc"

"""Single-formulation orchestration: gates, calibration, routing, actions.

`run_hts_formulation` is the only entry point the batch layer needs. It takes a
`FormulationBundle` that has already been loaded, runs the AESW and Fc modules,
applies the gates, calibrates the windows and returns one immutable result. A
failure inside one module is captured in the result rather than raised, so a
batch can continue with the next formulation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

from ..aesw.analysis import analyze_esw
from ..aesw.config import AESWConfig
from ..aesw.models import AESWResult, Boundary, Method, MethodResult, ReactionClass, StabilityWindow, Status
from ..fc.analysis import analyze_fc_peaks
from ..fc.config import FcConfig
from ..fc.manifest import FcDataset, FcTrace
from ..fc.models import FcMetadata, FcResult, FcStatus, ReferenceCalibration
from ..io import read_electrochem_file
from .actions import collect_actions
from .calibration import (
    FcCalibration, calibration_from_result, calibrate_window, convert_potential,
)
from .config import HtsConfig
from .gates import check_bundle, compare_pair, pair_acquisitions
from .models import (
    CalibratedPeak, CalibratedWindow, CalibrationMode, CalibrationState, ComparabilityReport,
    ConvertedPotential, FcCandidateSummary, FormulationBundle, GateFinding, GateSeverity,
    HtsFormulationResult, LoadedAcquisition, MeasurementRole, MethodSummary,
    PipelineStatus, RoutingDestination, SideCalibration, UncertaintyStatus,
)
from .routing import route

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ModuleConfigs:
    """The per-module configurations the pipeline was asked to use."""

    aesw: AESWConfig = AESWConfig()
    fc: FcConfig = FcConfig()


def _analyze_aesw(acquisition: LoadedAcquisition, config: AESWConfig) -> AESWResult:
    """Run the AESW module on one acquisition, keeping its input report."""
    result = analyze_esw(acquisition.data, config)
    warnings = tuple(dict.fromkeys(acquisition.report.warnings + result.warnings))
    return replace(result, warnings=warnings, input_report=acquisition.report)


def _analyze_fc(bundle: FormulationBundle, config: FcConfig) -> FcResult | None:
    """Run the Fc module on the formulation's Fc acquisitions.

    Returns None when the formulation has no Fc acquisition at all; a present but
    unusable acquisition still returns an `FcResult` with `DATA_ERROR`.
    """
    fc_acquisitions = bundle.fc
    if not fc_acquisitions:
        return None
    traces = []
    reference_calibration = None
    for acquisition in fc_acquisitions:
        entry = acquisition.entry
        metadata = FcMetadata(
            sample_id=entry.sample_id,
            formulation_id=entry.formulation_id,
            fc_concentration_mm=entry.fc_concentration_mm,
            temperature_k=entry.temperature_c + 273.15,
        )
        traces.append(FcTrace(
            trace_id=entry.file_path.stem,
            data=acquisition.data,
            fc=metadata,
        ))
        # Build reference calibration from the first Fc entry that declares it.
        # All Fc entries in a formulation should agree; conflicts are caught by
        # the comparability gate, not silently resolved here.
        if reference_calibration is None and entry.reference_calibration_potential_vs_li_v is not None:
            reference_calibration = ReferenceCalibration(
                reference_electrode=entry.reference_electrode,
                potential_vs_li_v=entry.reference_calibration_potential_vs_li_v,
                uncertainty_v=entry.reference_calibration_uncertainty_v or 0.0,
                basis=entry.reference_calibration_basis,
            )
    dataset = FcDataset(
        formulation_id=bundle.formulation_id,
        traces=tuple(traces),
        sample_id=bundle.acquisitions[0].entry.sample_id if bundle.acquisitions else None,
        reference_calibration=reference_calibration,
    )
    try:
        return analyze_fc_peaks(dataset, config)
    except Exception as error:  # noqa: BLE001 - a module failure is data, not a crash
        _LOGGER.warning("Fc analysis failed for %s: %s", bundle.formulation_id, error)
        return None


def _boundary_potential(boundary: Boundary | None) -> float | None:
    return None if boundary is None else boundary.potential_v


def _method_summary(direction: str, label: str,
                    methods: dict[Method, MethodResult]) -> MethodSummary:
    threshold = methods.get(Method.THRESHOLD)
    derivative = methods.get(Method.DERIVATIVE)
    tangent = methods.get(Method.TANGENT)
    values = [item.potential_v for item in (threshold, derivative, tangent)
              if item is not None and item.potential_v is not None]
    spread = None if len(values) < 2 else max(values) - min(values)
    return MethodSummary(
        direction=direction, boundary=label,
        threshold_v=None if threshold is None else threshold.potential_v,
        derivative_v=None if derivative is None else derivative.potential_v,
        tangent_v=None if tangent is None else tangent.potential_v,
        spread_v=spread, disagrees=False,
    )


def _collect_method_summaries(result: AESWResult, config: HtsConfig) -> tuple[MethodSummary, ...]:
    summaries: list[MethodSummary] = []
    for cycle in result.cycles:
        for branch in cycle.branches:
            direction = branch.raw.direction.value
            summaries.append(_method_summary(direction, "first", branch.first_method_results))
            summaries.append(_method_summary(direction, "sustained", branch.sustained_method_results))
    tolerance = config.routing.method_disagreement_v
    return tuple(
        MethodSummary(item.direction, item.boundary, item.threshold_v, item.derivative_v,
                      item.tangent_v, item.spread_v,
                      item.spread_v is not None and item.spread_v > tolerance + 1e-12)
        for item in summaries
    )


def _collect_peaks(result: AESWResult, aesw_entry: LoadedAcquisition | None,
                   calibration: FcCalibration | None,
                   comparability_allowed: bool) -> tuple[CalibratedPeak, ...]:
    peaks: list[CalibratedPeak] = []
    reference = None if aesw_entry is None else aesw_entry.entry.reference_electrode
    for event in result.local_peaks:
        for peak in event.peaks:
            if peak.potential_v is None:
                continue
            converted = convert_potential(peak.potential_v, reference, calibration, aesw_entry)
            state = (CalibrationState.FORMAL if converted.published
                     else CalibrationState.PROVISIONAL if calibration is not None
                     and calibration.status == "PROVISIONAL" and converted.value_v is not None
                     else CalibrationState.UNAVAILABLE)
            peaks.append(CalibratedPeak(
                branch_index=event.branch_index, cycle=event.cycle,
                direction=event.direction.value, classification=event.classification.value,
                e_peak_raw_v=peak.potential_v,
                e_peak_vs_fc_v=converted.value_v if state is CalibrationState.FORMAL else None,
                e_peak_vs_fc_provisional_v=(converted.value_v if state is CalibrationState.PROVISIONAL else None),
                reference_electrode=reference, calibration_state=state,
                uncertainty_status=converted.uncertainty_status, sigma_v=converted.sigma_v,
            ))
    return tuple(peaks)


def _side_for_group(
    group_id: str,
    fc_calibrations: dict[str, FcCalibration],
    aesw: LoadedAcquisition,
    fc: LoadedAcquisition | None,
    config: HtsConfig,
) -> SideCalibration:
    """Build the calibration side for one AESW acquisition's group."""
    report = ComparabilityReport(findings=compare_pair(aesw, fc, config.comparability) if fc is not None else ())
    calibration = fc_calibrations.get(group_id)
    return SideCalibration(group_id, calibration, report, aesw.entry.reference_electrode)


def _worst_aesw_status(results: tuple[AESWResult, ...]) -> Status | None:
    if not results:
        return None
    order = {Status.PASS: 0, Status.OUT_OF_RANGE: 1, Status.REVIEW: 2, Status.FAIL: 3}
    return max((result.status for result in results), key=lambda status: order[status])


def run_hts_formulation(
    bundle: FormulationBundle,
    config: HtsConfig = HtsConfig(),
    *,
    module_configs: ModuleConfigs | None = None,
) -> HtsFormulationResult:
    """Run the full pipeline for one formulation.

    The result always carries the raw AESW potentials and the routing decision.
    Calibrated fields are populated only when the gates allow them.
    """
    if not isinstance(bundle, FormulationBundle):
        raise TypeError("bundle must be a FormulationBundle")
    if not isinstance(config, HtsConfig):
        raise TypeError("config must be HtsConfig")
    modules = module_configs or ModuleConfigs()

    # 1. Structural gates on the bundle itself.
    bundle_findings = check_bundle(bundle, config)
    bundle_blocking = tuple(
        f"{item.code}: {item.message}" for item in bundle_findings if item.blocks_calibration
    )

    # 2. Run the AESW module on every AESW acquisition.
    aesw_results: list[tuple[MeasurementRole, AESWResult]] = []
    aesw_errors: list[str] = []
    for acquisition in bundle.aesw:
        try:
            result = _analyze_aesw(acquisition, modules.aesw)
        except Exception as error:  # noqa: BLE001
            _LOGGER.warning("AESW analysis failed for %s: %s", acquisition.entry.file_path.name, error)
            aesw_errors.append(f"{acquisition.entry.file_path.name}: {error}")
            continue
        aesw_results.append((acquisition.entry.measurement_role, result))

    # 3. Run the Fc module once per formulation.
    fc_result = _analyze_fc(bundle, modules.fc)
    fc_results: tuple[tuple[str, FcResult], ...] = ()
    if fc_result is not None:
        fc_results = ((bundle.formulation_id, fc_result),)

    # 4. Build calibration ports and comparability reports per group.
    fc_calibrations: dict[str, FcCalibration] = {}
    if fc_result is not None:
        for group in bundle.calibration_groups:
            fc_calibrations[group] = calibration_from_result(fc_result, group)

    comparability_reports: list[ComparabilityReport] = []
    side_calibrations: dict[str, SideCalibration] = {}
    for aesw in bundle.aesw:
        group = aesw.entry.group_key
        fc_acq = next((item for item in bundle.fc if item.entry.group_key == group), None)
        side = _side_for_group(group, fc_calibrations, aesw, fc_acq, config)
        side_calibrations[group] = side
        comparability_reports.append(side.comparability)

    # 5. Calibrate windows. A shared group calibrates both directions; split
    #    groups calibrate each side independently.
    first_window: CalibratedWindow | None = None
    sustained_window: CalibratedWindow | None = None
    calibration_mode = CalibrationMode.NONE
    calibration_state = CalibrationState.UNAVAILABLE

    if aesw_results:
        # Use the first AESW result's windows as the representative pair; the
        # batch layer can run additional acquisitions separately.
        representative = aesw_results[0][1]
        role = aesw_results[0][0]
        aesw_entry = next(item for item in bundle.aesw if item.entry.measurement_role is role)

        if len(bundle.calibration_groups) == 1:
            group = bundle.calibration_groups[0]
            side = side_calibrations.get(group)
            calibration_mode = CalibrationMode.SHARED
            first_window = calibrate_window(
                representative.first_window, side, aesw_entry, config,
                calibration_mode=calibration_mode,
            )
            sustained_window = calibrate_window(
                representative.sustained_window, side, aesw_entry, config,
                calibration_mode=calibration_mode,
            )
        else:
            # Split calibration: anodic and cathodic sides use their own group.
            calibration_mode = CalibrationMode.SPLIT_ANODIC_CATHODIC
            anodic_side = side_calibrations.get(
                next((g for g in bundle.calibration_groups
                      if any(item.entry.group_key == g and item.entry.measurement_role is MeasurementRole.AESW_ANODIC
                             for item in bundle.acquisitions)), bundle.calibration_groups[0])
            )
            cathodic_side = side_calibrations.get(
                next((g for g in bundle.calibration_groups
                      if any(item.entry.group_key == g and item.entry.measurement_role is MeasurementRole.AESW_CATHODIC
                             for item in bundle.acquisitions)), bundle.calibration_groups[-1])
            )
            first_window = _calibrate_split(
                representative.first_window, anodic_side, cathodic_side, aesw_entry, config,
            )
            sustained_window = _calibrate_split(
                representative.sustained_window, anodic_side, cathodic_side, aesw_entry, config,
            )

        if first_window is not None and first_window.reduction_vs_fc is not None:
            calibration_state = first_window.reduction_vs_fc.state

    # 6. Collect peaks, method summaries and candidates for review.
    local_peaks: list[CalibratedPeak] = []
    method_summaries: list[MethodSummary] = []
    fc_candidates: list[FcCandidateSummary] = []
    for _, result in aesw_results:
        local_peaks.extend(_collect_peaks(result, None, None, True))
        method_summaries.extend(_collect_method_summaries(result, config))
    if fc_result is not None:
        for candidate in fc_result.candidate_scores:
            pair = candidate.pair
            fc_candidates.append(FcCandidateSummary(
                rank=candidate.rank, pair_id=pair.pair_id,
                e_pa_v=pair.anodic.potential_v, e_pc_v=pair.cathodic.potential_v,
                e_mid_v=pair.midpoint_raw_v, delta_ep_v=pair.delta_ep_v,
                score=candidate.breakdown.score, selected=(candidate.rank == 1),
            ))

    # 7. Aggregate actions.
    actions = collect_actions(
        bundle.formulation_id,
        tuple(result for _, result in aesw_results),
        tuple(result for _, result in fc_results),
    )

    # 8. Route.
    routing = route(
        bundle.formulation_id,
        tuple(result for _, result in aesw_results),
        tuple(result for _, result in fc_results),
        (first_window, sustained_window),
        tuple(comparability_reports),
        bundle_blocking,
        config,
    )

    all_warnings = [
        warning
        for _, result in aesw_results
        for warning in result.warnings
    ] + [
        warning
        for _, result in fc_results
        for warning in result.warnings
    ]
    warnings = tuple(dict.fromkeys(all_warnings))

    return HtsFormulationResult(
        formulation_id=bundle.formulation_id,
        pipeline_status=routing.status,
        routing=routing,
        calibration_mode=calibration_mode,
        calibration_state=calibration_state,
        analysis_config=config,
        aesw_results=tuple(aesw_results),
        fc_results=fc_results,
        first_window=first_window,
        sustained_window=sustained_window,
        local_peaks=tuple(local_peaks),
        comparability=tuple(comparability_reports),
        method_summaries=tuple(method_summaries),
        fc_candidates=tuple(fc_candidates),
        actions=actions,
        warnings=warnings,
        review_reasons=routing.reasons,
        input_reports=tuple(
            report for acquisition in bundle.acquisitions for report in (acquisition.report,)
        ),
        error="; ".join(aesw_errors) if aesw_errors else None,
    )


def _calibrate_split(
    raw: StabilityWindow,
    anodic_side: SideCalibration | None,
    cathodic_side: SideCalibration | None,
    aesw_entry: LoadedAcquisition | None,
    config: HtsConfig,
) -> CalibratedWindow:
    """Calibrate one window with independent anodic and cathodic Fc results."""
    if anodic_side is None or cathodic_side is None:
        return calibrate_window(raw, None, aesw_entry, config,
                                calibration_mode=CalibrationMode.SPLIT_ANODIC_CATHODIC)
    # Convert each side with its own calibration, then recompute the width.
    reduction = calibrate_window(
        StabilityWindow(raw.reduction, None, None, raw.reason),
        cathodic_side, aesw_entry, config,
        calibration_mode=CalibrationMode.SPLIT_ANODIC_CATHODIC,
    )
    oxidation = calibrate_window(
        StabilityWindow(None, raw.oxidation, None, raw.reason),
        anodic_side, aesw_entry, config,
        calibration_mode=CalibrationMode.SPLIT_ANODIC_CATHODIC,
    )
    width = None
    if (reduction.reduction_vs_fc is not None and oxidation.oxidation_vs_fc is not None
            and reduction.reduction_vs_fc.value_v is not None
            and oxidation.oxidation_vs_fc.value_v is not None):
        candidate = oxidation.oxidation_vs_fc.value_v - reduction.reduction_vs_fc.value_v
        if candidate > config.calibration.minimum_window_v:
            width = candidate
    return CalibratedWindow(
        raw,
        reduction.reduction_vs_fc, oxidation.oxidation_vs_fc,
        reduction.reduction_vs_fc_provisional, oxidation.oxidation_vs_fc_provisional,
        width, None, CalibrationMode.SPLIT_ANODIC_CATHODIC,
    )

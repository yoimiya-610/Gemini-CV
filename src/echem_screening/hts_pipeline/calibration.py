"""Place AESW potentials on the Fc/Fc⁺ scale.

The pipeline never invents a conversion. A potential is moved only when the Fc
module released a midpoint that can be expressed against the AESW acquisition's
own reference scale:

- same reference label: ``E_vs_Fc = E - E_mid``;
- AESW reported against Li/Li⁺: ``E_vs_Fc = E - E_Fc_vs_Li``, where the Fc module
  publishes ``e_li_vs_fc_v`` only when it could place the midpoint on the lithium
  scale itself (directly, or through a measured reference calibration with a
  stated uncertainty).

Anything else is returned as unavailable with the reason, so a missing
calibration can never be mistaken for a measured value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..aesw.models import Boundary, StabilityWindow
from ..fc.config import FcConfig
from ..fc.models import FcResult
from ..fc.reference import is_lithium_reference, reference_key
from .config import CalibrationConfig, HtsConfig
from .models import (
    CalibratedWindow, CalibrationMode, CalibrationState, ConvertedPotential,
    LoadedAcquisition, MeasurementRole, SideCalibration, UncertaintyStatus,
)


@dataclass(frozen=True, slots=True)
class FcCalibration:
    """The Fc result reduced to the values calibration needs.

    `e_mid_v` is the released midpoint on the Fc acquisition's own reference
    scale. `sigma_fc_v` is the Fc midpoint uncertainty when the module measured
    one; it is `None` otherwise and is never replaced by a placeholder.
    """

    status: str
    confidence_score: float | None          # 0–1, as the Fc module reports it
    evidence_level: int
    e_mid_v: float | None
    sigma_fc_v: float | None
    reference_electrode: str | None
    group_id: str
    candidates: tuple[tuple[str, float, float, float], ...] = ()   # (pair_id, e_pa, e_pc, e_mid)
    warnings: tuple[str, ...] = ()
    recommended_actions: tuple[dict, ...] = ()
    e_li_vs_fc_v: float | None = None
    li_uncertainty_v: float | None = None
    reference_calibration_v: float | None = None

    @property
    def confidence_100(self) -> float | None:
        return None if self.confidence_score is None else self.confidence_score * 100.0


_FC_REFERENCE_CONFIG = FcConfig()


def _sigma_fc(result: FcResult) -> float | None:
    """The Fc midpoint uncertainty, or None when the module did not measure one.

    The budget's `combined()` already root-sum-squares the measured components
    (peak-window sensitivity, sampling resolution, replicate span, reference
    calibration). Components the module could not quantify stay in
    `unquantified_sources` and are not invented here.
    """
    combined = result.uncertainty.combined()
    return None if combined is None else float(combined)


def calibration_from_result(result: FcResult, group_id: str) -> FcCalibration:
    """Reduce an `FcResult` to the calibration port's view of it."""
    action = result.recommended_action
    return FcCalibration(
        status=result.status.value,
        confidence_score=result.confidence_score,
        evidence_level=int(result.evidence_level),
        e_mid_v=result.e_half_v,
        sigma_fc_v=_sigma_fc(result),
        reference_electrode=result.reference_electrode,
        group_id=group_id,
        candidates=tuple(
            (pair.pair_id, pair.anodic.potential_v, pair.cathodic.potential_v, pair.midpoint_raw_v)
            for pair in result.all_candidates[:5]
        ),
        warnings=result.warnings,
        recommended_actions=() if action is None else (action.as_dict(),),
        e_li_vs_fc_v=result.e_li_vs_fc_v,
        li_uncertainty_v=result.li_referenced_calibration_uncertainty_v,
        reference_calibration_v=result.uncertainty.reference_calibration_v,
    )


def _unavailable(source_v: float | None, reference: str | None,
                 reason: str) -> ConvertedPotential:
    return ConvertedPotential(None, source_v, reference, CalibrationState.UNAVAILABLE,
                              reason, None, None, None, UncertaintyStatus.UNAVAILABLE)


def convert_potential(
    potential_v: float | None,
    source_reference: str | None,
    calibration: FcCalibration | None,
    aesw_entry: LoadedAcquisition | None = None,
) -> ConvertedPotential:
    """Move one potential onto the Fc/Fc⁺ scale, or explain why it stays put."""
    if potential_v is None:
        return _unavailable(None, source_reference, "the AESW boundary has no resolved potential")
    if calibration is None:
        return _unavailable(potential_v, source_reference,
                            "no Fc calibration is available for this formulation")
    if calibration.e_mid_v is None and calibration.e_li_vs_fc_v is None:
        return _unavailable(potential_v, source_reference,
                            f"the Fc module did not release a midpoint (status {calibration.status})")
    if source_reference is None:
        return _unavailable(potential_v, source_reference,
                            "the AESW acquisition does not state a reference electrode")
    if calibration.reference_electrode is None:
        return _unavailable(potential_v, source_reference,
                            "the Fc result does not state its reference electrode")

    aesw_sigma = None if aesw_entry is None else aesw_entry.entry.aesw_boundary_sigma_v
    fc_sigma = calibration.sigma_fc_v
    parts = [value for value in (aesw_sigma, fc_sigma) if value is not None]
    combined = None if not parts else math.sqrt(sum(value * value for value in parts))
    sigma_status = (UncertaintyStatus.COMPLETE if len(parts) == 2
                    else UncertaintyStatus.PARTIAL if parts else UncertaintyStatus.UNAVAILABLE)

    same_reference = reference_key(source_reference) == reference_key(calibration.reference_electrode)
    if same_reference:
        if calibration.e_mid_v is None:
            return _unavailable(potential_v, source_reference,
                                "the Fc midpoint is withheld for this status")
        return ConvertedPotential(
            potential_v - calibration.e_mid_v, potential_v, source_reference,
            CalibrationState.FORMAL, None, combined, aesw_sigma, fc_sigma, sigma_status,
        )

    if is_lithium_reference(source_reference, _FC_REFERENCE_CONFIG):
        if calibration.e_li_vs_fc_v is None:
            return _unavailable(
                potential_v, source_reference,
                "the Fc result carries no lithium-referenced midpoint for this reference",
            )
        return ConvertedPotential(
            potential_v - calibration.e_li_vs_fc_v, potential_v, source_reference,
            CalibrationState.FORMAL, None, combined, aesw_sigma, fc_sigma, sigma_status,
        )

    return _unavailable(
        potential_v, source_reference,
        f"no measured path converts {source_reference} to the Fc reference "
        f"{calibration.reference_electrode}",
    )


def _boundary(boundary: Boundary | None, entry: LoadedAcquisition | None,
              calibration: FcCalibration | None, config: CalibrationConfig,
              *, provisional: bool) -> ConvertedPotential:
    """Convert one boundary, choosing the formal or provisional publication state."""
    reference = None if entry is None else entry.entry.reference_electrode
    converted = convert_potential(None if boundary is None else boundary.potential_v,
                                  reference, calibration, entry)
    if provisional and converted.value_v is not None and calibration is not None:
        state = CalibrationState.PROVISIONAL
        return ConvertedPotential(converted.value_v, converted.source_v, converted.source_reference,
                                  state, None, converted.sigma_v, converted.sigma_aesw_v,
                                  converted.sigma_fc_v, converted.uncertainty_status)
    if not provisional and calibration is not None and calibration.status == "PROVISIONAL":
        # A provisional midpoint never enters the formal fields, even when the
        # arithmetic succeeded; the provisional copy carries it instead.
        return ConvertedPotential(None, converted.source_v, converted.source_reference,
                                  CalibrationState.BLOCKED, "PROVISIONAL_CALIBRATION",
                                  None, converted.sigma_aesw_v, converted.sigma_fc_v,
                                  converted.uncertainty_status)
    return converted


def _window_width(reduction: ConvertedPotential | None, oxidation: ConvertedPotential | None,
                  config: CalibrationConfig) -> float | None:
    """`E_ox - E_red` on the Fc scale, positive only."""
    if reduction is None or oxidation is None:
        return None
    if reduction.value_v is None or oxidation.value_v is None:
        return None
    width = oxidation.value_v - reduction.value_v
    if width <= config.minimum_window_v:
        return None
    return width


def calibrate_window(
    raw: StabilityWindow,
    side: SideCalibration | None,
    aesw_entry: LoadedAcquisition | None,
    config: HtsConfig,
    *,
    calibration_mode: CalibrationMode = CalibrationMode.SHARED,
) -> CalibratedWindow:
    """Convert both boundaries of one window under one side's calibration.

    `side.fc_result` is an `FcCalibration` already reduced by
    `calibration_from_result`; `side.comparability.calibration_allowed` decides
    whether the gate lets it publish formally.
    """
    calibration = None if side is None else side.fc_result
    allowed = side is not None and side.comparability.calibration_allowed
    reference = None if aesw_entry is None else aesw_entry.entry.reference_electrode

    if calibration is None or not allowed:
        reason = None
        if calibration is None:
            reason = "no Fc calibration bound to this side"
        elif side is not None and side.comparability.blocking:
            reason = "; ".join(item.code for item in side.comparability.blocking)
        empty = ConvertedPotential(None, None, reference, CalibrationState.UNAVAILABLE,
                                   reason, None, None, None, UncertaintyStatus.UNAVAILABLE)
        return CalibratedWindow(raw, empty, empty, empty, empty, None, None,
                                CalibrationMode.NONE, reason)

    provisional = calibration.status == "PROVISIONAL"
    reduction = _boundary(raw.reduction, aesw_entry, calibration, config.calibration,
                          provisional=False)
    oxidation = _boundary(raw.oxidation, aesw_entry, calibration, config.calibration,
                          provisional=False)
    reduction_p = _boundary(raw.reduction, aesw_entry, calibration, config.calibration,
                            provisional=True)
    oxidation_p = _boundary(raw.oxidation, aesw_entry, calibration, config.calibration,
                            provisional=True)

    width = _window_width(reduction, oxidation, config.calibration)
    width_p = _window_width(reduction_p, oxidation_p, config.calibration)
    return CalibratedWindow(
        raw, reduction, oxidation, reduction_p, oxidation_p,
        width, width_p, calibration_mode,
    )

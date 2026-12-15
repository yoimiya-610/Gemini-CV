"""Data models of the HTS pipeline.

Potentials without a suffix are on the instrument-reported reference scale, in
volts. Fields ending in `_vs_fc` are on the Fc/Fc⁺ scale and are written only
after the calibration gate has accepted the internal standard.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING

from ..aesw.models import AESWResult, Method, MethodResult, ReactionClass, StabilityWindow, Status
from ..fc.models import FcResult
from ..io import ElectrochemData, InputReport
from .config import HtsConfig

if TYPE_CHECKING:
    from .calibration import FcCalibration


class MeasurementRole(StrEnum):
    """What a manifest row is for. The role, never the file name, decides grouping."""

    AESW_ANODIC = "aesw_anodic"
    AESW_CATHODIC = "aesw_cathodic"
    AESW_FULL_CV = "aesw_full_cv"
    FC_BLANK = "fc_blank"
    FC_SPIKED = "fc_spiked"

    @property
    def is_aesw(self) -> bool:
        return self in {MeasurementRole.AESW_ANODIC, MeasurementRole.AESW_CATHODIC, MeasurementRole.AESW_FULL_CV}

    @property
    def is_fc(self) -> bool:
        return self in {MeasurementRole.FC_BLANK, MeasurementRole.FC_SPIKED}


class PipelineStatus(StrEnum):
    READY_FOR_MODELING = "READY_FOR_MODELING"
    PROVISIONAL = "PROVISIONAL"
    NEEDS_HUMAN_REVIEW = "NEEDS_HUMAN_REVIEW"
    NEEDS_RETEST = "NEEDS_RETEST"
    DATA_ERROR = "DATA_ERROR"


class RoutingDestination(StrEnum):
    MODELING = "modeling"
    PROVISIONAL_POOL = "provisional_pool"
    REVIEW_QUEUE = "review_queue"
    RETEST_QUEUE = "retest_queue"
    ERROR_LOG = "error_log"


class CalibrationMode(StrEnum):
    """How the two sides of a window were placed on the Fc scale."""

    SHARED = "shared"
    SPLIT_ANODIC_CATHODIC = "split_anodic_cathodic"
    NONE = "none"


class CalibrationState(StrEnum):
    """Why a converted field was or was not written."""

    FORMAL = "formal"
    PROVISIONAL = "provisional"
    BLOCKED = "blocked"
    UNAVAILABLE = "unavailable"


class UncertaintyStatus(StrEnum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"


class GateSeverity(StrEnum):
    """How a comparability finding affects calibration and routing."""

    BLOCKING = "blocking"
    WARNING = "warning"
    INFO = "info"


@dataclass(frozen=True, slots=True)
class ManifestEntry:
    """One acquisition as declared by the manifest, before its file is read.

    `aesw_boundary_sigma_v` is the only way an AESW boundary uncertainty enters
    the pipeline: the AESW module does not report one. It is optional, and a
    missing value is reported as missing rather than replaced.
    """

    file_path: Path
    formulation_id: str
    sample_id: str
    batch_id: str
    measurement_role: MeasurementRole
    reference_electrode: str
    working_electrode: str
    temperature_c: float
    measurement_timestamp: datetime
    fc_concentration_mm: float | None = None
    calibration_group_id: str | None = None
    electrode_area_cm2: float | None = None
    scan_rate_v_s: float | None = None
    aesw_boundary_sigma_v: float | None = None
    reference_calibration_potential_vs_li_v: float | None = None
    reference_calibration_uncertainty_v: float | None = None
    reference_calibration_basis: str | None = None
    source_row: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.file_path, Path):
            raise TypeError("file_path must be a Path")
        for name in ("formulation_id", "sample_id", "batch_id", "reference_electrode", "working_electrode"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
            object.__setattr__(self, name, value.strip())
        if not isinstance(self.measurement_role, MeasurementRole):
            object.__setattr__(self, "measurement_role", MeasurementRole(self.measurement_role))
        if not isinstance(self.measurement_timestamp, datetime):
            raise TypeError("measurement_timestamp must be a datetime")
        for name in ("temperature_c", "fc_concentration_mm", "electrode_area_cm2", "scan_rate_v_s",
                     "aesw_boundary_sigma_v", "reference_calibration_potential_vs_li_v",
                     "reference_calibration_uncertainty_v"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            object.__setattr__(self, name, float(value))
        if self.electrode_area_cm2 is not None and self.electrode_area_cm2 <= 0:
            raise ValueError("electrode_area_cm2 must be positive")
        if self.scan_rate_v_s is not None and self.scan_rate_v_s <= 0:
            raise ValueError("scan_rate_v_s must be positive")
        if self.fc_concentration_mm is not None and self.fc_concentration_mm < 0:
            raise ValueError("fc_concentration_mm must be nonnegative")
        if self.aesw_boundary_sigma_v is not None and self.aesw_boundary_sigma_v < 0:
            raise ValueError("aesw_boundary_sigma_v must be nonnegative")
        if self.reference_calibration_uncertainty_v is not None and self.reference_calibration_uncertainty_v < 0:
            raise ValueError("reference_calibration_uncertainty_v must be nonnegative")
        basis = self.reference_calibration_basis
        if basis is not None:
            if not isinstance(basis, str) or not basis.strip():
                raise ValueError("reference_calibration_basis must be a nonempty string when present")
            object.__setattr__(self, "reference_calibration_basis", basis.strip())
        group = self.calibration_group_id
        if group is not None:
            if not isinstance(group, str) or not group.strip():
                raise ValueError("calibration_group_id must be a nonempty string when present")
            object.__setattr__(self, "calibration_group_id", group.strip())

    @property
    def group_key(self) -> str:
        """The calibration group, defaulting to one shared group per formulation."""
        return self.calibration_group_id or ""


@dataclass(frozen=True, slots=True)
class Manifest:
    """A parsed, unread batch manifest."""

    path: Path
    entries: tuple[ManifestEntry, ...]
    batch_id: str | None = None
    reference_calibration_potential_vs_li_v: float | None = None
    reference_calibration_uncertainty_v: float | None = None
    reference_calibration_basis: str | None = None


class ManifestError(ValueError):
    """The manifest is malformed. The code names the contract that was broken."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class LoadedAcquisition:
    """One manifest row after its file has been read."""

    entry: ManifestEntry
    data: ElectrochemData
    report: InputReport


@dataclass(frozen=True, slots=True, eq=False)
class FormulationBundle:
    """Every acquisition that belongs to one formulation, grouped by role.

    AESW and Fc files are associated only through the manifest fields. Nothing
    here inspects a file name.
    """

    formulation_id: str
    acquisitions: tuple[LoadedAcquisition, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.formulation_id, str) or not self.formulation_id.strip():
            raise ValueError("formulation_id must be a nonempty string")
        if not self.acquisitions or not all(isinstance(item, LoadedAcquisition) for item in self.acquisitions):
            raise ValueError("acquisitions must contain at least one LoadedAcquisition")
        foreign = [item.entry.formulation_id for item in self.acquisitions
                   if item.entry.formulation_id != self.formulation_id]
        if foreign:
            raise ValueError(f"acquisition formulation_id does not match the bundle: {foreign[0]!r}")
        object.__setattr__(self, "acquisitions", tuple(self.acquisitions))

    def by_role(self, role: MeasurementRole) -> tuple[LoadedAcquisition, ...]:
        return tuple(item for item in self.acquisitions if item.entry.measurement_role is role)

    @property
    def aesw(self) -> tuple[LoadedAcquisition, ...]:
        return tuple(item for item in self.acquisitions if item.entry.measurement_role.is_aesw)

    @property
    def fc(self) -> tuple[LoadedAcquisition, ...]:
        return tuple(item for item in self.acquisitions if item.entry.measurement_role.is_fc)

    @property
    def calibration_groups(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item.entry.group_key for item in self.acquisitions))


@dataclass(frozen=True, slots=True)
class GateFinding:
    """One comparability or contamination check and how seriously it counts."""

    code: str
    severity: GateSeverity
    message: str
    blocks_calibration: bool


@dataclass(frozen=True, slots=True)
class ComparabilityReport:
    """The full gate result for one AESW acquisition against its Fc calibration."""

    findings: tuple[GateFinding, ...]

    @property
    def calibration_allowed(self) -> bool:
        return not any(item.blocks_calibration for item in self.findings)

    @property
    def blocking(self) -> tuple[GateFinding, ...]:
        return tuple(item for item in self.findings if item.severity is GateSeverity.BLOCKING)

    @property
    def warnings(self) -> tuple[GateFinding, ...]:
        return tuple(item for item in self.findings if item.severity is GateSeverity.WARNING)

    def codes(self) -> tuple[str, ...]:
        return tuple(item.code for item in self.findings)


@dataclass(frozen=True, slots=True)
class ConvertedPotential:
    """One potential moved onto the Fc/Fc⁺ scale, or the reason it was not."""

    value_v: float | None
    source_v: float | None
    source_reference: str | None
    state: CalibrationState
    reason: str | None = None
    sigma_v: float | None = None
    sigma_aesw_v: float | None = None
    sigma_fc_v: float | None = None
    uncertainty_status: UncertaintyStatus = UncertaintyStatus.UNAVAILABLE

    @property
    def published(self) -> bool:
        return self.value_v is not None and self.state is CalibrationState.FORMAL


@dataclass(frozen=True, slots=True)
class CalibratedPeak:
    """A local AESW event with its peak potential on both scales."""

    branch_index: int
    cycle: int
    direction: str
    classification: str
    e_peak_raw_v: float | None
    e_peak_vs_fc_v: float | None
    e_peak_vs_fc_provisional_v: float | None
    reference_electrode: str | None
    calibration_state: CalibrationState
    uncertainty_status: UncertaintyStatus
    sigma_v: float | None


@dataclass(frozen=True, slots=True)
class CalibratedWindow:
    """One stability window after calibration, with the raw values kept beside it."""

    raw: StabilityWindow
    reduction_vs_fc: ConvertedPotential | None
    oxidation_vs_fc: ConvertedPotential | None
    reduction_vs_fc_provisional: ConvertedPotential | None
    oxidation_vs_fc_provisional: ConvertedPotential | None
    width_vs_fc_v: float | None
    width_vs_fc_provisional_v: float | None
    calibration_mode: CalibrationMode
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class SideCalibration:
    """Which Fc result calibrated one side of the window, and whether it may."""

    group_id: str
    fc_result: "FcCalibration | None"
    comparability: ComparabilityReport
    reference_electrode: str | None


@dataclass(frozen=True, slots=True)
class MethodSummary:
    """The three onset estimates for one boundary, so a reviewer can see the spread."""

    direction: str
    boundary: str
    threshold_v: float | None
    derivative_v: float | None
    tangent_v: float | None
    spread_v: float | None
    disagrees: bool


@dataclass(frozen=True, slots=True)
class FcCandidateSummary:
    """One ranked Fc pair, reduced to what a reviewer needs to choose among them."""

    rank: int
    pair_id: str
    e_pa_v: float
    e_pc_v: float
    e_mid_v: float
    delta_ep_v: float
    score: float | None
    selected: bool


@dataclass(frozen=True, slots=True)
class AggregatedAction:
    """One deduplicated next-experiment suggestion.

    This is a structured recommendation for a scheduler to read. It never names
    an instrument command, a port or a hardware address.
    """

    formulation_id: str
    priority: int
    source_module: str
    action: str
    reason: str
    suggested_parameters: tuple[tuple[str, str], ...] = ()
    source_text: str | None = None

    def as_dict(self) -> dict:
        payload = {
            "formulation_id": self.formulation_id,
            "priority": self.priority,
            "source_module": self.source_module,
            "action": self.action,
            "reason": self.reason,
        }
        if self.suggested_parameters:
            payload["suggested_parameters"] = dict(self.suggested_parameters)
        if self.source_text is not None:
            payload["source_text"] = self.source_text
        return payload


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    """The first matching rule, plus every rule that would also have matched."""

    status: PipelineStatus
    destination: RoutingDestination
    rule: str
    reasons: tuple[str, ...]
    also_matched: tuple[str, ...] = ()
    copy_to_review: bool = False


@dataclass(frozen=True, slots=True, eq=False)
class HtsFormulationResult:
    """The complete pipeline output for one formulation.

    Raw AESW potentials are always present. The `*_vs_fc` fields are populated
    only when the calibration gate accepted the internal standard, and the
    provisional fields only for a provisional one.
    """

    formulation_id: str
    pipeline_status: PipelineStatus
    routing: RoutingDecision
    calibration_mode: CalibrationMode
    calibration_state: CalibrationState
    analysis_config: HtsConfig
    aesw_results: tuple[tuple[MeasurementRole, AESWResult], ...] = ()
    fc_results: tuple[tuple[str, FcResult], ...] = ()
    first_window: CalibratedWindow | None = None
    sustained_window: CalibratedWindow | None = None
    local_peaks: tuple[CalibratedPeak, ...] = ()
    e_li_vs_fc_v: float | None = None
    comparability: tuple[ComparabilityReport, ...] = ()
    method_summaries: tuple[MethodSummary, ...] = ()
    fc_candidates: tuple[FcCandidateSummary, ...] = ()
    actions: tuple[AggregatedAction, ...] = ()
    warnings: tuple[str, ...] = ()
    review_reasons: tuple[str, ...] = ()
    input_reports: tuple[InputReport, ...] = ()
    error: str | None = None
    is_human_reviewed: bool = False
    diagnostics: dict = field(default_factory=dict)

    @property
    def aesw_status(self) -> Status | None:
        if not self.aesw_results:
            return None
        return _worst_aesw(tuple(result.status for _, result in self.aesw_results))

    @property
    def aesw_confidence(self) -> float | None:
        scores = [result.confidence_score.score for _, result in self.aesw_results]
        return min(scores) if scores else None

    @property
    def fc_status(self):
        if not self.fc_results:
            return None
        return _worst_fc(tuple(result.status for _, result in self.fc_results))

    @property
    def fc_confidence(self) -> float | None:
        """Fc confidence on the 0–100 scale, or None when the module withheld it."""
        scores = [result.confidence_score for _, result in self.fc_results if result.confidence_score is not None]
        return min(scores) * 100.0 if scores else None

    @property
    def fc_evidence_level(self) -> int | None:
        levels = [int(result.evidence_level) for _, result in self.fc_results]
        return min(levels) if levels else None

    @property
    def reference_electrode(self) -> str | None:
        electrodes = {result.reference_electrode for _, result in self.aesw_results}
        electrodes.discard(None)
        if len(electrodes) == 1:
            return electrodes.pop()
        return None

    def formal_value(self, side: str, *, sustained: bool) -> float | None:
        window = self.sustained_window if sustained else self.first_window
        if window is None:
            return None
        converted = window.oxidation_vs_fc if side == "oxidation" else window.reduction_vs_fc
        return None if converted is None else converted.value_v

    def provisional_value(self, side: str, *, sustained: bool) -> float | None:
        window = self.sustained_window if sustained else self.first_window
        if window is None:
            return None
        converted = (window.oxidation_vs_fc_provisional if side == "oxidation"
                     else window.reduction_vs_fc_provisional)
        return None if converted is None else converted.value_v


_AESW_ORDER = {Status.PASS: 0, Status.OUT_OF_RANGE: 1, Status.REVIEW: 2, Status.FAIL: 3}


def _worst_aesw(statuses: tuple[Status, ...]) -> Status:
    return max(statuses, key=lambda status: _AESW_ORDER[status])


def _worst_fc(statuses: tuple) -> object:
    from ..fc.models import FcStatus

    order = {FcStatus.PASS: 0, FcStatus.PROVISIONAL: 1, FcStatus.AMBIGUOUS: 2,
             FcStatus.FAIL: 3, FcStatus.DATA_ERROR: 4}
    return max(statuses, key=lambda status: order[status])


def method_spread(results: dict[Method, MethodResult]) -> float | None:
    """The range of the onset estimates that a boundary's methods produced."""
    accepted = [result.potential_v for result in results.values() if result.potential_v is not None]
    if len(accepted) < 2:
        return None
    return max(accepted) - min(accepted)

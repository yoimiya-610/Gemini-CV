"""Immutable Fc/Fc⁺ data models.

Potentials are in volts on the instrument-reported reference scale unless a
field name ends in `_vs_fc`. Currents follow the configured `CurrentMode`
signal unit and are never silently reinterpreted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from math import isfinite
from numbers import Real

import numpy as np

from ..io import ElectrochemData, ExperimentMetadata, InputReport
from ..io.models import FloatArray, IndexArray
from ..preprocess import ScanBranch, ScanDirection
from ..preprocess.signals import LinearFit
from .config import CurrentMode, FcConfig


class EvidenceLevel(IntEnum):
    """How much independent supporting evidence the acquisition carries."""

    SINGLE_CURVE = 0
    WITH_BLANK = 1
    CONCENTRATION_SERIES = 2
    CONCENTRATION_AND_SCAN_RATE = 3


class FcStatus(StrEnum):
    PASS = "PASS"
    PROVISIONAL = "PROVISIONAL"
    AMBIGUOUS = "AMBIGUOUS"
    FAIL = "FAIL"
    DATA_ERROR = "DATA_ERROR"


class EvidenceState(StrEnum):
    """Per-component outcome used by the scoring table."""

    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    NOT_PROVIDED = "NOT_PROVIDED"
    UNUSABLE = "UNUSABLE"


class BaselineModel(StrEnum):
    COTTRELL = "cottrell"
    EXPONENTIAL = "exponential"
    LINEAR = "linear"


class ControlMode(StrEnum):
    DIFFUSION = "diffusion"
    SURFACE = "surface"
    MIXED = "mixed"
    INSUFFICIENT = "INSUFFICIENT"


class Severity(StrEnum):
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass(frozen=True, slots=True)
class QCFlag:
    code: str
    message: str
    severity: Severity = Severity.WARNING
    value: float | None = None
    unit: str | None = None


@dataclass(frozen=True, slots=True)
class FcMetadata:
    """Fc-specific metadata that the shared `ExperimentMetadata` does not carry."""

    sample_id: str | None = None
    formulation_id: str | None = None
    fc_concentration_mm: float | None = None
    temperature_k: float | None = None
    solvent_id: str | None = None
    dilution_fraction: float | None = None
    electrode_preparation: str | None = None
    role: str | None = None

    def __post_init__(self) -> None:
        for name in ("fc_concentration_mm", "temperature_k", "dilution_fraction"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            if name == "fc_concentration_mm" and value < 0:
                raise ValueError("fc_concentration_mm must be nonnegative")
            if name == "temperature_k" and value <= 0:
                raise ValueError("temperature_k must be positive")
            if name == "dilution_fraction" and not 0 < value <= 1:
                raise ValueError("dilution_fraction must be in (0, 1]")
            object.__setattr__(self, name, float(value))
        for name in ("sample_id", "formulation_id", "solvent_id", "electrode_preparation", "role"):
            value = getattr(self, name)
            if value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{name} must be a nonempty string")
                object.__setattr__(self, name, value.strip())

    @property
    def is_blank(self) -> bool:
        return self.fc_concentration_mm is not None and self.fc_concentration_mm == 0


@dataclass(frozen=True, slots=True, eq=False)
class FcTrace:
    """One acquisition plus the Fc metadata that qualifies it."""

    trace_id: str
    data: ElectrochemData
    fc: FcMetadata = FcMetadata()
    reference_drift_bound_v: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.trace_id, str) or not self.trace_id.strip():
            raise ValueError("trace_id must be a nonempty string")
        if not isinstance(self.data, ElectrochemData):
            raise TypeError("data must be ElectrochemData")
        if not isinstance(self.fc, FcMetadata):
            raise TypeError("fc must be FcMetadata")
        drift = self.reference_drift_bound_v
        if drift is not None and (isinstance(drift, bool) or not isinstance(drift, Real) or not isfinite(drift) or drift < 0):
            raise ValueError("reference_drift_bound_v must be a finite nonnegative number")

    @property
    def metadata(self) -> ExperimentMetadata:
        return self.data.metadata


@dataclass(frozen=True, slots=True)
class ReferenceCalibration:
    """Measured offset of a non-lithium reference against Li/Li⁺."""

    reference_electrode: str
    potential_vs_li_v: float
    uncertainty_v: float
    basis: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.reference_electrode, str) or not self.reference_electrode.strip():
            raise ValueError("reference_electrode must be a nonempty string")
        for name in ("potential_vs_li_v", "uncertainty_v"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            object.__setattr__(self, name, float(value))
        if self.uncertainty_v < 0:
            raise ValueError("uncertainty_v must be nonnegative")


@dataclass(frozen=True, slots=True, eq=False)
class FcDataset:
    """All acquisitions that belong to one formulation."""

    formulation_id: str
    traces: tuple[FcTrace, ...]
    sample_id: str | None = None
    reference_calibration: ReferenceCalibration | None = None
    primary_trace_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.formulation_id, str) or not self.formulation_id.strip():
            raise ValueError("formulation_id must be a nonempty string")
        if not self.traces or not all(isinstance(item, FcTrace) for item in self.traces):
            raise ValueError("traces must contain at least one FcTrace")
        identifiers = [item.trace_id for item in self.traces]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("trace_id values must be unique within a dataset")
        if self.primary_trace_id is not None and self.primary_trace_id not in identifiers:
            raise ValueError("primary_trace_id does not match any trace")
        object.__setattr__(self, "traces", tuple(self.traces))

    @property
    def blank_trace(self) -> FcTrace | None:
        blanks = [item for item in self.traces if item.fc.is_blank]
        return blanks[0] if len(blanks) == 1 else None

    @property
    def spiked_traces(self) -> tuple[FcTrace, ...]:
        return tuple(item for item in self.traces if not item.fc.is_blank)

    @property
    def concentrations_mm(self) -> tuple[float, ...]:
        values = sorted({item.fc.fc_concentration_mm for item in self.traces if item.fc.fc_concentration_mm is not None})
        return tuple(values)

    @property
    def spiked_concentrations_mm(self) -> tuple[float, ...]:
        """Nonzero concentrations, which are what a gradient is built from."""
        return tuple(value for value in self.concentrations_mm if value > 0)

    @property
    def scan_rates_v_s(self) -> tuple[float, ...]:
        values = {item.metadata.scan_rate_v_s for item in self.traces}
        return tuple(sorted(value for value in values if value is not None))

    def evidence_level(self) -> EvidenceLevel:
        """Level follows the evidence actually present, not the trace count.

        A blank is a single extra acquisition. A concentration series needs at
        least two nonzero levels; `0 mM` alone is a blank, not a gradient.
        """
        gradient = len(self.spiked_concentrations_mm) >= 2
        has_blank = self.blank_trace is not None
        multiple_rates = len(self.scan_rates_v_s) >= 2
        if gradient and multiple_rates and has_blank:
            return EvidenceLevel.CONCENTRATION_AND_SCAN_RATE
        if gradient:
            return EvidenceLevel.CONCENTRATION_SERIES
        if has_blank or multiple_rates:
            return EvidenceLevel.WITH_BLANK
        return EvidenceLevel.SINGLE_CURVE


@dataclass(frozen=True, slots=True, eq=False)
class PreparedBranch:
    """One scan branch mapped onto an analysis grid at its original reference."""

    raw: ScanBranch
    metadata: ExperimentMetadata
    mode: CurrentMode
    progress_v: FloatArray
    potential_v: FloatArray
    time_s: FloatArray
    original_indices: IndexArray
    signal: FloatArray
    smoothed: FloatArray
    corrected: FloatArray
    signed_signal: FloatArray
    noise_sigma: float
    background: LinearFit | None
    reverse_baseline: ReverseBaseline | None
    baseline_model: BaselineModel
    background_span_start_v: float
    background_span_end_v: float
    resampled: bool
    smoothing_points: int
    smoothing_width_v: float
    discarded_fraction: float
    measured_scan_rate_v_s: float
    flags: tuple[QCFlag, ...] = ()

    @property
    def warnings(self) -> tuple[str, ...]:
        """Messages of the preparation flags, kept for plain-text consumers."""
        return tuple(flag.message for flag in self.flags)

    @property
    def direction(self) -> ScanDirection:
        return self.raw.direction

    @property
    def sign(self) -> int:
        return self.direction.sign

    @property
    def signal_unit(self) -> str:
        return self.mode.signal_unit

    @property
    def stable_end_progress_v(self) -> float:
        return float(self.to_progress(self.background_span_end_v))

    def to_potential(self, progress_v: float) -> float:
        return float(self.raw.potential_v[0] + self.sign * progress_v)

    def to_progress(self, potential_v: float) -> float:
        return float(self.sign * (potential_v - self.raw.potential_v[0]))


@dataclass(frozen=True, slots=True)
class ReverseBaseline:
    """Cottrell or exponential decay fitted after the switching vertex."""

    model: BaselineModel
    intercept: float
    coefficient: float
    time_origin_s: float | None
    exponential_tau_s: float | None
    fit_span: tuple[float, float]
    r_squared: float | None
    rmse: float
    residual_sigma: float
    n_points: int
    baseline_at_peak: float
    alternatives: tuple[str, ...] = ()
    origin_hit_bound: bool = False

    def predict_seconds(self, tau: FloatArray) -> FloatArray:
        if self.model is BaselineModel.EXPONENTIAL:
            assert self.exponential_tau_s is not None
            return self.intercept + self.coefficient * np.exp(-tau / self.exponential_tau_s)
        assert self.time_origin_s is not None
        return self.intercept + self.coefficient * (tau + self.time_origin_s) ** -0.5


@dataclass(frozen=True, slots=True)
class VertexFit:
    potential_v: float | None
    signal: float | None
    r_squared: float | None
    reason: str | None
    sample_index: int


@dataclass(frozen=True, slots=True)
class CyclePeak:
    """A detected peak on one direction of one cycle."""

    peak_id: str
    trace_id: str
    cycle: int
    branch_index: int
    direction: ScanDirection
    curve_role: str
    potential_v: float
    raw_potential_v: float
    discrete_potential_v: float
    source_index: int
    raw_current: float
    corrected_current: float
    corrected_signal: float
    corrected_current_a: float
    prominence: float
    width_v: float
    half_width_v: float | None
    half_potential_offset_v: float | None
    area: float
    signal_unit: str
    charge_unit: str
    snr: float | None
    symmetry: float | None
    overlap: bool
    vertex: VertexFit
    position_sensitivity_v: float | None = None
    baseline: LinearFit | None = None
    reverse_baseline: ReverseBaseline | None = None
    qc_flags: tuple[QCFlag, ...] = ()

    @property
    def has_continuous_position(self) -> bool:
        return self.vertex.potential_v is not None and self.vertex.reason is None


@dataclass(frozen=True, slots=True)
class BlankComparison:
    """Nine-point comparability audit between spiked and blank acquisitions."""

    comparable: bool
    reasons: tuple[str, ...]
    comparable_fields: tuple[str, ...]
    failed_fields: tuple[str, ...]
    reference_shift_v: float | None
    reference_shift_uncertainty_v: float | None
    flags: tuple[QCFlag, ...] = ()


@dataclass(frozen=True, slots=True)
class DifferenceResult:
    """Spiked minus blank current on the spiked acquisition potential grid."""

    oxidation: FloatArray | None
    reduction: FloatArray | None
    potential_oxidation_v: FloatArray | None
    potential_reduction_v: FloatArray | None
    reference_shift_v: float | None
    comparable_width_v: float | None
    flags: tuple[QCFlag, ...] = ()


@dataclass(frozen=True, slots=True)
class PeakPair:
    """Anodic/cathodic pairing with corrected separation and midpoint."""

    pair_id: str
    anodic: CyclePeak
    cathodic: CyclePeak
    delta_ep_raw_v: float
    delta_ep_corr_v: float | None
    midpoint_raw_v: float
    midpoint_corrected_v: float | None
    midpoint_candidate_v: float
    current_ratio: float | None
    ir_shift_v: float | None
    theoretical_delta_ep_v: float
    theoretical_half_width_v: float
    evidence_level: EvidenceLevel = EvidenceLevel.SINGLE_CURVE
    flags: tuple[QCFlag, ...] = ()

    @property
    def delta_ep_v(self) -> float:
        return self.delta_ep_raw_v if self.delta_ep_corr_v is None else self.delta_ep_corr_v


@dataclass(frozen=True, slots=True)
class ConcentrationEvidence:
    """Peak-current versus concentration regression for one pair."""

    slope: float | None
    intercept: float | None
    r_squared: float | None
    rmse: float | None
    n_levels: int
    nonzero_levels: int
    span_mm: float
    state: EvidenceState
    reason: str | None = None
    anodic: bool = True


@dataclass(frozen=True, slots=True)
class PointwiseResponse:
    """Per-potential concentration regression `I(E, C) = a(E) + b(E) C`."""

    potential_v: FloatArray
    intercept: FloatArray
    slope: FloatArray
    residual_sigma: FloatArray
    usable_fraction: FloatArray
    peak_potentials_v: tuple[float, ...]
    state: EvidenceState
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ScanRateEvidence:
    """Peak current versus square-root scan rate and the fitted exponent."""

    exponent: float | None
    exponent_uncertainty: float | None
    diffusion_r_squared: float | None
    n_rates: int
    rate_span_ratio: float | None
    control: ControlMode
    state: EvidenceState
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    """One weighted scoring component with an explicit state."""

    name: str
    weight: float
    state: EvidenceState
    score: float | None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ScoreBreakdown:
    items: tuple[EvidenceItem, ...]
    raw_score: float
    level_cap: float
    level: EvidenceLevel
    deductions: tuple[str, ...]
    factor: float

    @property
    def score(self) -> float:
        capped = min(self.level_cap, self.raw_score)
        return min(self.level_cap, capped * self.factor)


@dataclass(frozen=True, slots=True)
class CandidateScore:
    """One ranked candidate with the exact evidence that produced its score.

    Every candidate is reported, not only the winner. A reader must be able to
    check why a pair lost, so the breakdown keeps the per-component states,
    weights and deductions rather than a single number.
    """

    rank: int
    pair: PeakPair
    breakdown: ScoreBreakdown

    @property
    def score(self) -> float:
        return self.breakdown.score


@dataclass(frozen=True, slots=True)
class UncertaintyBudget:
    """Only measured components are reported; nothing is fabricated."""

    aesw_independent_v: float | None = None
    fc_midpoint_v: float | None = None
    peak_window_sensitivity_v: float | None = None
    reference_calibration_v: float | None = None
    sampling_resolution_v: float | None = None
    replicate_span_v: float | None = None
    unquantified_sources: tuple[str, ...] = ()
    status: str = "unavailable"

    def combined(self) -> float | None:
        parts = [value for value in (
            self.aesw_independent_v, self.fc_midpoint_v, self.peak_window_sensitivity_v,
            self.reference_calibration_v, self.sampling_resolution_v,
        ) if value is not None]
        return float(np.sqrt(np.sum(np.square(parts)))) if parts else None


@dataclass(frozen=True, slots=True)
class RecommendedAction:
    action: str
    reason: str
    priority: int
    source: str = "fc"
    fc_concentration_mm: float | None = None
    parameters: tuple[tuple[str, str], ...] = ()

    def as_dict(self) -> dict:
        payload = {"action": self.action, "priority": self.priority, "source_module": self.source,
                   "reason": self.reason}
        if self.fc_concentration_mm is not None:
            payload["fc_concentration_mM"] = self.fc_concentration_mm
        if self.parameters:
            payload["suggested_parameters"] = dict(self.parameters)
        return payload


@dataclass(frozen=True, slots=True, eq=False)
class FcResult:
    """Complete Fc analysis output for one formulation."""

    sample_id: str
    formulation_id: str
    status: FcStatus
    evidence_level: EvidenceLevel
    confidence_score: float | None
    warnings: tuple[str, ...]
    recommended_action: RecommendedAction | None
    reference_electrode: str | None
    analysis_config: FcConfig
    e_pa_raw_v: float | None = None
    e_pc_raw_v: float | None = None
    e_pa_corr_v: float | None = None
    e_pc_corr_v: float | None = None
    e_pa_v: float | None = None
    e_pc_v: float | None = None
    e_mid_candidate_v: float | None = None
    e_half_v: float | None = None
    delta_ep_raw_v: float | None = None
    delta_ep_corr_v: float | None = None
    delta_ep_v: float | None = None
    current_ratio: float | None = None
    i_pa: float | None = None
    i_pc: float | None = None
    peak_half_width_v: tuple[float | None, float | None] | None = None
    half_potential_offset_v: tuple[float | None, float | None] | None = None
    uncertainty: UncertaintyBudget = UncertaintyBudget()
    score_breakdown: ScoreBreakdown | None = None
    candidate_scores: tuple[CandidateScore, ...] = ()
    flags: tuple[QCFlag, ...] = ()
    top_candidates: tuple[PeakPair, ...] = ()
    all_candidates: tuple[PeakPair, ...] = ()
    concentration_fit_results: tuple[ConcentrationEvidence, ...] = ()
    pointwise_response: PointwiseResponse | None = None
    scan_rate_fit_results: tuple[ScanRateEvidence, ...] = ()
    blank_comparison: BlankComparison | None = None
    difference: DifferenceResult | None = None
    native_peaks: tuple[CyclePeak, ...] = ()
    prepared: tuple[PreparedBranch, ...] = ()
    diagnostics: dict = field(default_factory=dict)
    input_reports: tuple[InputReport, ...] = ()
    reference_calibration: ReferenceCalibration | None = None
    e_li_vs_fc_v: float | None = None
    li_referenced_calibration_uncertainty_v: float | None = None

    @property
    def E_mid_Fc(self) -> float | None:
        """Alias kept for the platform summary contract."""
        return self.e_half_v

    @property
    def passes(self) -> bool:
        return self.status is FcStatus.PASS

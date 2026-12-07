"""Structured AESW inputs and results. All unqualified potentials are in volts."""

from dataclasses import dataclass
from enum import StrEnum

from ..io import ElectrochemData, ExperimentMetadata, InputReport
from ..io.models import FloatArray, IndexArray
from ..preprocess import ScanBranch, ScanDirection
from ..preprocess.signals import LinearFit
from .config import AESWConfig, CurrentMode


class Status(StrEnum):
    PASS = "PASS"
    REVIEW = "REVIEW"
    FAIL = "FAIL"
    OUT_OF_RANGE = "OUT_OF_RANGE"


class Method(StrEnum):
    THRESHOLD = "A"
    DERIVATIVE = "B"
    TANGENT = "C"


class MethodStatus(StrEnum):
    AVAILABLE = "AVAILABLE"
    UNAVAILABLE = "UNAVAILABLE"


class ReactionClass(StrEnum):
    LOCAL_PEAK = "LOCAL_PEAK"
    SUSTAINED_REACTION = "SUSTAINED_REACTION"
    OVERLAPPED = "OVERLAPPED"
    AMBIGUOUS = "AMBIGUOUS"


class Trend(StrEnum):
    RISING = "RISING"
    FALLING = "FALLING"
    FLAT = "FLAT"
    INSUFFICIENT = "INSUFFICIENT"


@dataclass(frozen=True, slots=True)
class PotentialSpan:
    """Bounds are ordered in acquisition direction, including for reduction scans."""

    start_v: float
    end_v: float

    @property
    def width_v(self) -> float:
        return abs(self.end_v - self.start_v)


@dataclass(frozen=True, slots=True)
class BackgroundFit:
    fit: LinearFit
    potential_span: PotentialSpan
    auto_selected: bool
    shifted_after_reversal: bool
    noise_sigma: float
    systematic_error: float
    endpoint_prediction_sigma: float
    reliable: bool


@dataclass(frozen=True, slots=True, eq=False)
class PreparedBranch:
    raw: ScanBranch
    metadata: ExperimentMetadata
    mode: CurrentMode
    progress_v: FloatArray
    potential_v: FloatArray
    time_s: FloatArray
    original_indices: IndexArray
    advancing_indices: IndexArray
    raw_signal: FloatArray
    raw_corrected: FloatArray
    signal: FloatArray
    smoothed: FloatArray
    background: FloatArray
    corrected: FloatArray
    signed_signal: FloatArray
    background_fit: BackgroundFit
    resampled: bool
    smoothing_points: int
    smoothing_width_v: float
    max_sampling_gap_v: float
    discarded_fraction: float
    measured_scan_rate_v_s: float
    warnings: tuple[str, ...]

    @property
    def direction(self) -> ScanDirection:
        return self.raw.direction

    @property
    def sign(self) -> int:
        return self.direction.sign

    def to_potential(self, progress_v: float) -> float:
        return float(self.raw.potential_v[0] + self.sign * progress_v)

    def to_progress(self, potential_v: float) -> float:
        return float(self.sign * (potential_v - self.raw.potential_v[0]))

    @property
    def stable_end_progress_v(self) -> float:
        return self.to_progress(self.background_fit.potential_span.end_v)


@dataclass(frozen=True, slots=True)
class MethodCandidate:
    potential_v: float
    extent: PotentialSpan
    meets_width: bool


@dataclass(frozen=True, slots=True)
class TangentDiagnostics:
    background_fit: LinearFit
    background_span: PotentialSpan
    growth_fit: LinearFit
    growth_span: PotentialSpan
    corrected_growth_r_squared: float
    intersection_v: float


@dataclass(frozen=True, slots=True)
class MethodResult:
    method: Method
    status: MethodStatus
    potential_v: float | None = None
    reason: str | None = None
    candidates: tuple[MethodCandidate, ...] = ()
    absolute_threshold: float | None = None
    effective_threshold: float | None = None
    threshold_unit: str | None = None
    derivative_at_onset: float | None = None
    derivative_peak: float | None = None
    derivative_background_median: float | None = None
    derivative_background_sigma: float | None = None
    tangent: TangentDiagnostics | None = None


@dataclass(frozen=True, slots=True)
class PeakFeatures:
    potential_v: float | None
    signal_at_peak: float | None
    raw_index: int
    grid_index: int
    discrete_potential_v: float
    discrete_signal: float
    prominence: float
    fwhm_v: float
    width_v: float
    shape_left_v: float
    shape_right_v: float
    fit_r_squared: float | None
    charge: float
    refinement_reason: str | None = None
    envelope_excess: float | None = None


@dataclass(frozen=True, slots=True)
class OverlapEvidence:
    peak: PeakFeatures
    wall_onset_candidate_v: float | None
    flank_span: PotentialSpan
    curvature_at_shoulder: float
    curvature_background_sigma: float
    envelope_height: float
    segmented_fit_gain: float


@dataclass(frozen=True, slots=True)
class ReactionEvent:
    index: int
    branch_index: int
    cycle: int
    direction: ScanDirection
    classification: ReactionClass
    span: PotentialSpan
    threshold_intervals: tuple[PotentialSpan, ...]
    above_threshold_width_v: float
    onset_v: float | None
    wall_onset_candidate_v: float | None
    starts_above_threshold: bool
    peaks: tuple[PeakFeatures, ...]
    max_directional_signal: float
    charge: float
    signal_unit: str
    charge_unit: str
    recovery_fraction: float | None
    recovery_interval: PotentialSpan | None
    post_peak_observation_v: float | None
    post_event_trend: Trend
    post_event_slope_per_v: float | None
    terminal_above_threshold_fraction: float | None
    terminal_above_recovery_fraction: float | None
    overlaps: tuple[OverlapEvidence, ...]
    peak_shapes_overlap: bool
    reasons: tuple[str, ...]
    overlapping_event_indices: tuple[int, ...] = ()
    terminal_dropout: bool = False


@dataclass(frozen=True, slots=True)
class QualityComponent:
    name: str
    fraction: float
    max_points: float
    points: float
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class QualityScore:
    score: float
    components: tuple[QualityComponent, ...]
    deductions: tuple[str, ...]
    basis: str = "heuristic"


@dataclass(frozen=True, slots=True)
class PotentialLimit:
    operator: str
    potential_v: float


@dataclass(frozen=True, slots=True)
class Boundary:
    status: Status
    potential_v: float | None = None
    candidate_v: float | None = None
    limit: PotentialLimit | None = None
    reason: str | None = None
    event_index: int | None = None
    confidence_score: QualityScore | None = None


@dataclass(frozen=True, slots=True)
class StabilityWindow:
    reduction: Boundary | None
    oxidation: Boundary | None
    width_v: float | None
    reason: str | None


@dataclass(frozen=True, slots=True)
class SensitivityResult:
    threshold: float
    unit: str
    method_a: MethodResult
    first: Boundary
    sustained: Boundary


@dataclass(frozen=True, slots=True, eq=False)
class BranchResult:
    raw: ScanBranch
    prepared: PreparedBranch | None
    first: Boundary
    sustained: Boundary
    events: tuple[ReactionEvent, ...]
    method_results: dict[Method, MethodResult]
    first_method_results: dict[Method, MethodResult]
    sustained_method_results: dict[Method, MethodResult]
    sensitivity: tuple[SensitivityResult, ...]
    status: Status
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True, eq=False)
class CycleResult:
    cycle: int
    branches: tuple[BranchResult, ...]
    oxidation_branch_index: int | None
    reduction_branch_index: int | None
    first_window: StabilityWindow
    sustained_window: StabilityWindow
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PeakChange:
    initial_event_index: int
    later_event_index: int
    initial_peak: PeakFeatures
    later_peak: PeakFeatures
    potential_change_v: float
    signal_magnitude_ratio: float
    charge_magnitude_ratio: float | None


@dataclass(frozen=True, slots=True)
class DirectionComparison:
    direction: ScanDirection
    comparable: bool
    reason: str | None
    peak_changes: tuple[PeakChange, ...] = ()
    unmatched_initial_peaks: int = 0
    unmatched_later_peaks: int = 0
    sustained_onset_change_v: float | None = None
    sustained_signal_ratio: float | None = None
    behaviors: tuple[str, ...] = ()
    consistency: float | None = None


@dataclass(frozen=True, slots=True)
class CycleComparison:
    initial_cycle: int
    later_cycle: int
    directions: tuple[DirectionComparison, ...]
    first_width_change_v: float | None
    sustained_width_change_v: float | None


@dataclass(frozen=True, slots=True, eq=False)
class AESWResult:
    first_window: StabilityWindow
    sustained_window: StabilityWindow
    local_peaks: tuple[ReactionEvent, ...]
    method_results: dict[ScanDirection, dict[Method, MethodResult]]
    confidence_score: QualityScore
    status: Status
    warnings: tuple[str, ...]
    recommended_action: str
    reference_electrode: str | None
    analysis_config: AESWConfig
    metadata: ExperimentMetadata
    mode: CurrentMode
    signal_unit: str
    charge_unit: str
    report_cycle: int | None
    cycles: tuple[CycleResult, ...]
    cycle_comparisons: tuple[CycleComparison, ...]
    input_report: InputReport | None = None
    raw_data: ElectrochemData | None = None

    @property
    def E_red_first(self) -> float | None:
        boundary = self.first_window.reduction
        return None if boundary is None else boundary.potential_v

    @property
    def E_ox_first(self) -> float | None:
        boundary = self.first_window.oxidation
        return None if boundary is None else boundary.potential_v

    @property
    def E_red_sustained(self) -> float | None:
        boundary = self.sustained_window.reduction
        return None if boundary is None else boundary.potential_v

    @property
    def E_ox_sustained(self) -> float | None:
        boundary = self.sustained_window.oxidation
        return None if boundary is None else boundary.potential_v

    @property
    def ESW_first(self) -> float | None:
        return self.first_window.width_v

    @property
    def ESW_sustained(self) -> float | None:
        return self.sustained_window.width_v

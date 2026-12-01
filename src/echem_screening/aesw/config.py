"""Validated AESW configuration shared by the in-memory API and YAML loader."""

from dataclasses import dataclass, field, fields, is_dataclass
from enum import StrEnum
from functools import lru_cache
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from types import UnionType
from typing import get_args, get_origin, get_type_hints

import yaml
from yaml.constructor import ConstructorError

from ..io import ExperimentMetadata
from ..io.config import InputConfig
from ..preprocess import ScanSplitConfig


class CurrentMode(StrEnum):
    CURRENT_DENSITY = "current_density"
    CURRENT = "current"

    @property
    def signal_unit(self) -> str:
        return "mA/cm²" if self is CurrentMode.CURRENT_DENSITY else "A"

    @property
    def charge_unit(self) -> str:
        return "mC/cm²" if self is CurrentMode.CURRENT_DENSITY else "C"


@lru_cache(maxsize=None)
def _annotations(cls: type) -> dict:
    return get_type_hints(cls)


def _checked(value, annotation, name: str):
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is UnionType:
        if value is None and type(None) in args:
            return None
        alternatives = tuple(kind for kind in args if kind is not type(None))
        if len(alternatives) == 1:
            return _checked(value, alternatives[0], name)
        for alternative in alternatives:
            try:
                return _checked(value, alternative, name)
            except ValueError:
                continue
    if origin is tuple:
        if not isinstance(value, (list, tuple)) or (args[-1] is not Ellipsis and len(value) != len(args)):
            raise ValueError(f"{name} has an invalid sequence or length")
        types = [args[0]] * len(value) if args[-1] is Ellipsis else args
        return tuple(_checked(item, kind, name) for item, kind in zip(value, types))
    if is_dataclass(annotation):
        if isinstance(value, annotation):
            return value
        if isinstance(value, dict):
            declarations = _annotations(annotation)
            unknown = set(value) - declarations.keys()
            if unknown:
                raise ValueError(f"unknown field(s) in {name}: {', '.join(sorted(map(str, unknown)))}")
            return annotation(**{
                key: _checked(item, declarations[key], f"{name}.{key}") for key, item in value.items()
            })
    if annotation is float and isinstance(value, Real) and not isinstance(value, bool) and isfinite(value):
        return float(value)
    if annotation is int and isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    if annotation is bool and isinstance(value, bool):
        return value
    if isinstance(annotation, type) and issubclass(annotation, StrEnum) and isinstance(value, str):
        try:
            return annotation(value)
        except ValueError as error:
            raise ValueError(f"invalid value for {name}: {value!r}") from error
    if annotation is str and isinstance(value, str):
        return value
    raise ValueError(f"invalid value or type for {name}: {value!r}")


def _positive(default):
    return field(default=default, metadata={"gt": 0})


def _nonnegative(default):
    return field(default=default, metadata={"ge": 0})


def _fraction(default: float):
    return field(default=default, metadata={"ge": 0, "le": 1})


class _Section:
    __slots__ = ()

    def __post_init__(self) -> None:
        for declaration in fields(self):
            name = declaration.name
            value = _checked(getattr(self, name), _annotations(type(self))[name], name)
            bounds = declaration.metadata
            if value is not None and (
                ("gt" in bounds and value <= bounds["gt"])
                or ("ge" in bounds and value < bounds["ge"])
                or ("le" in bounds and value > bounds["le"])
            ):
                raise ValueError(f"{name} is outside its allowed range: {value}")
            object.__setattr__(self, name, value)


@dataclass(frozen=True, slots=True)
class PreprocessConfig(_Section):
    scan: ScanSplitConfig = ScanSplitConfig()
    smoothing_width_v: float = _positive(0.020)
    smoothing_polyorder: int = _positive(2)
    spacing_tolerance: float = _fraction(0.05)
    min_branch_points: int = _positive(25)
    min_branch_span_v: float = _positive(0.12)
    max_sampling_gap_v: float = _positive(0.045)
    max_grid_points: int = _positive(50_001)
    max_discarded_fraction: float = _fraction(0.25)
    oxidation_stable_range_v: tuple[float, float] | None = None
    reduction_stable_range_v: tuple[float, float] | None = None
    auto_stable_skip_v: float = _nonnegative(0.024)
    auto_stable_width_v: float = _positive(0.16)
    auto_stable_end_fraction: float = _fraction(0.28)
    min_background_width_v: float = _positive(0.040)
    min_background_points: int = _positive(9)
    huber_delta: float = _positive(1.5)
    huber_max_iterations: int = _positive(30)
    background_systematic_fraction: float = _positive(0.45)
    background_prediction_sigma_fraction: float = _positive(0.45)

    def __post_init__(self) -> None:
        _Section.__post_init__(self)
        if min(self.min_branch_points, self.max_grid_points, self.min_background_points) < 5:
            raise ValueError("branch, grid, and background minima must allow at least five points")
        if self.max_grid_points < self.min_branch_points:
            raise ValueError("max_grid_points is smaller than min_branch_points")
        if self.auto_stable_width_v < self.min_background_width_v or self.auto_stable_end_fraction == 0:
            raise ValueError("automatic background window must allow the minimum fit width")
        for interval in (self.oxidation_stable_range_v, self.reduction_stable_range_v):
            if interval is not None and interval[1] - interval[0] < self.min_background_width_v:
                raise ValueError("stable ranges must be increasing and at least min_background_width_v wide")


def _threshold_grid(values: tuple[float, ...], name: str) -> None:
    if any(value <= 0 for value in values) or len(set(values)) != len(values):
        raise ValueError(f"{name} must contain unique positive values")


@dataclass(frozen=True, slots=True)
class ThresholdConfig(_Section):
    density_threshold_ma_cm2: float = _positive(0.1)
    current_threshold_a: float | None = _positive(None)
    noise_multiplier: float = _positive(5.0)
    min_width_v: float = _positive(0.030)
    sensitivity_density_ma_cm2: tuple[float, ...] = (0.01, 0.05, 0.1, 0.5)
    sensitivity_current_a: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        _Section.__post_init__(self)
        _threshold_grid(self.sensitivity_density_ma_cm2, "sensitivity_density_ma_cm2")
        _threshold_grid(self.sensitivity_current_a, "sensitivity_current_a")


@dataclass(frozen=True, slots=True)
class DerivativeConfig(_Section):
    noise_multiplier: float = _positive(5.0)
    min_width_v: float = _positive(0.012)
    floor_fraction: float = _nonnegative(0.03)


@dataclass(frozen=True, slots=True)
class TangentConfig(_Section):
    fit_widths_v: tuple[float, ...] = (0.045, 0.070, 0.100)
    min_points: int = _positive(8)
    min_r_squared: float = _fraction(0.96)
    min_rise_fraction: float = _positive(0.35)
    max_rmse_to_rise: float = _fraction(0.12)
    max_extrapolation_v: float = _positive(0.14)
    fit_refine_span_v: float = _positive(0.075)
    search_stride_v: float = _positive(0.008)
    max_starts: int = _positive(200)
    max_fit_points: int = _positive(256)

    def __post_init__(self) -> None:
        _Section.__post_init__(self)
        _threshold_grid(self.fit_widths_v, "fit_widths_v")
        if not self.fit_widths_v or not 3 <= self.min_points <= self.max_fit_points:
            raise ValueError("tangent fits require positive widths and a valid point range")


@dataclass(frozen=True, slots=True)
class EventConfig(_Section):
    recovery_fraction: float = _fraction(0.25)
    recovery_noise_multiplier: float = _nonnegative(2.0)
    min_recovery_width_v: float = _positive(0.055)
    sustained_tail_width_v: float = _positive(0.12)
    min_tail_above_threshold_fraction: float = _fraction(0.65)
    min_tail_above_recovery_fraction: float = _fraction(0.86)
    max_bridged_dip_v: float = _nonnegative(0.022)
    peak_prominence_fraction: float = _positive(0.45)
    peak_noise_multiplier: float = _nonnegative(3.0)
    peak_fit_top_fraction: float = _fraction(0.90)
    peak_fit_radius_v: float = _positive(0.026)
    peak_width_rel_height: float = _fraction(0.90)
    decline_width_v: float = _positive(0.055)
    decline_peak_drop_fraction: float = _fraction(0.22)
    decline_step_fraction: float = _fraction(0.80)
    late_peak_drop_fraction: float = _fraction(0.10)
    trend_width_v: float = _positive(0.10)
    trend_change_fraction: float = _positive(0.25)
    overlap_half_widths_v: tuple[float, ...] = (0.028, 0.042, 0.060)
    overlap_lookback_v: float = _positive(0.095)
    overlap_curvature_noise_multiplier: float = _nonnegative(3.0)
    overlap_curvature_floor_fraction: float = _positive(0.02)
    overlap_curvature_rebound_fraction: float = _fraction(0.12)
    overlap_height_fraction: float = _positive(0.55)
    overlap_flank_fit_ratio: float = _positive(3.0)
    overlap_flank_inner_fraction: float = _fraction(0.65)
    overlap_min_flank_slope_fraction: float = _fraction(0.45)
    overlap_context_width_v: float = _positive(0.085)
    overlap_context_rise_fraction: float = _nonnegative(0.30)
    overlap_context_noise_multiplier: float = _nonnegative(2.0)
    overlap_envelope_quantile: float = _fraction(0.35)
    overlap_segment_gain: float = _fraction(0.30)
    overlap_max_candidates: int = _positive(16)

    def __post_init__(self) -> None:
        _Section.__post_init__(self)
        _threshold_grid(self.overlap_half_widths_v, "overlap_half_widths_v")
        if not self.overlap_half_widths_v:
            raise ValueError("overlap_half_widths_v cannot be empty")
        if not 0 < self.recovery_fraction < 1 or self.peak_width_rel_height < 0.5:
            raise ValueError("invalid recovery fraction or peak width measurement level")
        if not 0 < self.peak_fit_top_fraction < 1 or not 0 < self.overlap_flank_inner_fraction < 1:
            raise ValueError("invalid peak top or overlap flank fraction")
        if not 0 < self.min_tail_above_threshold_fraction <= self.min_tail_above_recovery_fraction:
            raise ValueError("terminal occupancy fractions must be positive and ordered")
        if self.max_bridged_dip_v >= min(self.min_recovery_width_v, self.sustained_tail_width_v):
            raise ValueError("bridged dips must be shorter than recovery and sustained widths")


@dataclass(frozen=True, slots=True)
class CycleConfig(_Section):
    report_cycle: int | None = _nonnegative(None)
    max_scan_rate_relative_difference: float = _fraction(0.20)
    peak_match_tolerance_v: float = _positive(0.075)
    decay_fraction: float = _fraction(0.30)
    onset_shift_v: float = _positive(0.05)
    history_lookahead_v: float = _positive(0.12)
    history_signal_factor: float = _positive(1.0)


@dataclass(frozen=True, slots=True)
class QualityWeights(_Section):
    signal_to_noise: float = _nonnegative(20.0)
    background_fit: float = _nonnegative(20.0)
    method_agreement: float = _nonnegative(15.0)
    observation: float = _nonnegative(15.0)
    classification: float = _nonnegative(25.0)
    repeatability: float = _nonnegative(10.0)

    def __post_init__(self) -> None:
        _Section.__post_init__(self)
        if not any(getattr(self, item.name) > 0 for item in fields(self) if item.name != "repeatability"):
            raise ValueError("at least one non-repeatability quality weight must be positive")


@dataclass(frozen=True, slots=True)
class QualityConfig(_Section):
    pass_score: float = _fraction(0.75)
    snr_target: float = _positive(10.0)
    method_disagreement_v: float = _positive(0.100)
    crosscheck_growth_v: float = _positive(0.19)
    weights: QualityWeights = QualityWeights()


class PlotFormat(StrEnum):
    PNG = "png"
    SVG = "svg"
    PDF = "pdf"


@dataclass(frozen=True, slots=True)
class PlotConfig(_Section):
    enabled: bool = True
    export_individual_plots: bool = False
    formats: tuple[PlotFormat, ...] = (PlotFormat.PNG,)
    dpi: int = _positive(180)
    summary_derivative_clip_ratio: float = _positive(4.0)

    def __post_init__(self) -> None:
        _Section.__post_init__(self)
        if not self.formats or len(set(self.formats)) != len(self.formats):
            raise ValueError("plot formats must be nonempty and unique")
        if self.summary_derivative_clip_ratio <= 1:
            raise ValueError("summary_derivative_clip_ratio must exceed one")


@dataclass(frozen=True, slots=True)
class AESWConfig(_Section):
    mode: CurrentMode = CurrentMode.CURRENT_DENSITY
    metadata: ExperimentMetadata = ExperimentMetadata()
    preprocess: PreprocessConfig = PreprocessConfig()
    threshold: ThresholdConfig = ThresholdConfig()
    derivative: DerivativeConfig = DerivativeConfig()
    tangent: TangentConfig = TangentConfig()
    events: EventConfig = EventConfig()
    cycles: CycleConfig = CycleConfig()
    quality: QualityConfig = QualityConfig()
    input: InputConfig = InputConfig()
    plotting: PlotConfig = PlotConfig()

    def __post_init__(self) -> None:
        _Section.__post_init__(self)
        if self.mode is CurrentMode.CURRENT and self.threshold.current_threshold_a is None:
            raise ValueError("current mode requires an explicit current_threshold_a")
        if self.events.sustained_tail_width_v < self.threshold.min_width_v:
            raise ValueError("sustained_tail_width_v cannot be shorter than the threshold minimum width")
        if self.events.recovery_noise_multiplier >= self.threshold.noise_multiplier:
            raise ValueError("the recovery noise multiplier must be below the detection multiplier")

    @property
    def absolute_threshold(self) -> float:
        if self.mode is CurrentMode.CURRENT_DENSITY:
            return self.threshold.density_threshold_ma_cm2
        assert self.threshold.current_threshold_a is not None
        return self.threshold.current_threshold_a

    @property
    def sensitivity_thresholds(self) -> tuple[float, ...]:
        if self.mode is CurrentMode.CURRENT_DENSITY:
            return self.threshold.sensitivity_density_ma_cm2
        return self.threshold.sensitivity_current_a


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in mapping:
                raise ConstructorError(None, None, f"non-string or duplicate configuration key: {key!r}", key_node.start_mark)
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def load_config(path: str | Path) -> AESWConfig:
    """Load a YAML mapping. Omitted keys use dataclass defaults."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        contents = yaml.load(stream, Loader=_UniqueKeyLoader)
    return _checked({} if contents is None else contents, AESWConfig, "AESWConfig")

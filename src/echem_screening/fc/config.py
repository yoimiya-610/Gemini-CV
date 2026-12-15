"""Configuration for Fc/Fc⁺ internal-standard analysis.

All potentials are in volts on the instrument-reported reference scale and all
currents are in amperes unless a field name states otherwise. The defaults are
engineering starting values that have not been calibrated against real
measurements; every threshold is intended to be revised from evidence.
"""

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
    """Validate dataclass sections and coerce YAML scalars to declared types."""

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


class CurrentMode(StrEnum):
    """Signal scale used for peak currents, matching the AESW convention."""

    CURRENT_DENSITY = "current_density"
    CURRENT = "current"

    @property
    def signal_unit(self) -> str:
        return "mA/cm²" if self is CurrentMode.CURRENT_DENSITY else "mA"


@dataclass(frozen=True, slots=True)
class PreprocessConfig(_Section):
    scan: ScanSplitConfig = ScanSplitConfig()
    smoothing_width_v: float = _positive(0.020)
    smoothing_polyorder: int = _positive(2)
    spacing_tolerance: float = _fraction(0.05)
    min_branch_points: int = _positive(25)
    min_branch_span_v: float = _positive(0.120)
    max_sampling_gap_v: float = _positive(0.045)
    max_grid_points: int = _positive(50_001)
    max_discarded_fraction: float = _fraction(0.25)

    def __post_init__(self) -> None:
        _Section.__post_init__(self)
        if min(self.min_branch_points, self.max_grid_points) < 5:
            raise ValueError("branch and grid minima must allow at least five points")
        if self.max_grid_points < self.min_branch_points:
            raise ValueError("max_grid_points is smaller than min_branch_points")


@dataclass(frozen=True, slots=True)
class PeakConfig(_Section):
    """Candidate detection and continuous peak-top refinement."""

    minimum_prominence_fraction: float = _positive(0.045)
    minimum_noise_multiplier: float = _nonnegative(5.0)
    minimum_absolute_prominence: float = _nonnegative(0.005)
    minimum_width_v: float = _positive(0.008)
    peak_top_fraction: float = _fraction(0.90)
    peak_fit_radius_v: float = _positive(0.030)
    fit_window_factors: tuple[float, ...] = (0.75, 1.25)
    maximum_position_sensitivity_v: float = _positive(0.002)
    merge_tolerance_v: float = _positive(0.015)
    overlap_width_fraction: float = _fraction(0.60)
    half_width_relative_tolerance: float = _positive(0.35)
    detrended_window_v: float = _positive(0.180)
    detrended_prominence_multiplier: float = _positive(1.5)

    def __post_init__(self) -> None:
        _Section.__post_init__(self)
        if not 0 < self.peak_top_fraction < 1:
            raise ValueError("peak_top_fraction must be strictly between zero and one")
        if any(item <= 0 for item in self.fit_window_factors) or len(set(self.fit_window_factors)) != len(self.fit_window_factors):
            raise ValueError("fit_window_factors must be unique and positive")


@dataclass(frozen=True, slots=True)
class BaselineConfig(_Section):
    """Cottrell reverse-scan baseline with a robust linear forward baseline."""

    forward_window_v: float = _positive(0.100)
    forward_minimum_width_v: float = _positive(0.025)
    minimum_points: int = _positive(9)
    huber_delta: float = _positive(1.5)
    huber_max_iterations: int = _positive(30)
    maximum_extrapolation_v: float = _positive(0.160)
    cottrell_minimum_width_v: float = _positive(0.060)
    cottrell_stop_offset_v: float = _positive(0.120)
    cottrell_target_offset_v: float = _positive(0.170)
    cottrell_time_origin_bounds_s: tuple[float, float] = (-120.0, 120.0)
    cottrell_time_origin_grid_points: int = _positive(241)
    cottrell_origin_prior_s: float = _positive(20.0)
    cottrell_origin_prior_weight: float = _nonnegative(0.02)
    cottrell_minimum_r_squared: float = _fraction(0.90)
    exponential_time_bounds_s: tuple[float, float] = (0.2, 200.0)
    exponential_grid_points: int = _positive(241)
    model_sensitivity_v: float = _positive(0.005)
    linear_fallback_offset_v: float = _positive(0.170)
    minimum_noise_floor: float = _positive(1e-12)

    def __post_init__(self) -> None:
        _Section.__post_init__(self)
        low, high = self.cottrell_time_origin_bounds_s
        if not low < 0 <= high:
            raise ValueError("cottrell_time_origin_bounds_s must bracket zero with a negative lower bound")
        low, high = self.exponential_time_bounds_s
        if not 0 < low < high:
            raise ValueError("exponential_time_bounds_s must be positive and increasing")
        if self.cottrell_stop_offset_v >= self.maximum_extrapolation_v:
            raise ValueError("the Cottrell fit stop must stay inside the maximum extrapolation span")


@dataclass(frozen=True, slots=True)
class BlankConfig(_Section):
    density_tolerance: float = _fraction(0.05)
    potential_window_tolerance_v: float = _positive(0.010)
    scan_rate_tolerance: float = _fraction(0.05)
    temperature_tolerance_k: float = _positive(2.0)
    dilution_tolerance: float = _fraction(0.01)
    minimum_common_width_v: float = _positive(0.100)
    minimum_points: int = _positive(15)
    maximum_reference_shift_v: float = _positive(0.030)
    maximum_reference_uncertainty_v: float = _positive(0.005)
    background_shift_fraction: float = _positive(0.25)
    artifact_match_v: float = _positive(0.120)
    artifact_balance_fraction: float = _fraction(0.30)
    artifact_excursion_fraction: float = _fraction(0.12)
    other_peak_relative_prominence: float = _fraction(0.45)
    matched_peak_relative_prominence: float = _fraction(0.50)


@dataclass(frozen=True, slots=True)
class PairConfig(_Section):
    maximum_separation_v: float = _positive(0.400)
    extended_separation_v: float = _positive(0.650)
    warning_low_v: float = _positive(0.045)
    warning_high_v: float = _positive(0.250)
    preferred_low_v: float = _positive(0.055)
    preferred_high_v: float = _positive(0.120)
    preferred_ratio_low: float = _positive(0.85)
    preferred_ratio_high: float = _positive(1.15)
    instability_ratio: float = _fraction(0.70)
    maximum_ratio: float = _positive(1.50)
    midpoint_stability_target_v: float = _positive(0.005)
    match_tolerance_v: float = _positive(0.025)
    theoretical_unit_v: float = _positive(0.025693)
    deviation_sigma_v: float = _positive(0.040)
    ratio_sigma: float = _positive(0.25)
    half_width_tolerance: float = _positive(0.35)

    def __post_init__(self) -> None:
        _Section.__post_init__(self)
        if not 0 < self.preferred_low_v < self.preferred_high_v < self.warning_high_v:
            raise ValueError("preferred separation bounds must be ordered inside the warning bounds")
        if self.warning_low_v >= self.maximum_separation_v:
            raise ValueError("the separation warning must stay below the pairing search limit")


@dataclass(frozen=True, slots=True)
class ConcentrationConfig(_Section):
    minimum_levels: int = _positive(3)
    minimum_nonzero_levels: int = _positive(2)
    minimum_span_mm: float = _positive(0.50)
    minimum_r_squared: float = _fraction(0.90)
    maximum_residual_fraction: float = _fraction(0.15)
    peak_stability_v: float = _positive(0.020)
    minimum_response_ma: float = _positive(0.008)
    maximum_shape_change_fraction: float = _fraction(0.35)
    two_level_r_squared_cap: float = _fraction(0.40)
    pointwise_grid_points: int = _positive(401)
    pointwise_minimum_prominence_fraction: float = _positive(0.10)

    def __post_init__(self) -> None:
        _Section.__post_init__(self)
        if self.minimum_nonzero_levels > self.minimum_levels:
            raise ValueError("minimum_nonzero_levels cannot exceed minimum_levels")


@dataclass(frozen=True, slots=True)
class ScanRateConfig(_Section):
    minimum_scan_rates: int = _positive(3)
    minimum_span_ratio: float = _positive(4.0)
    diffusion_target: float = _positive(0.50)
    surface_target: float = _positive(1.0)
    exponent_tolerance: float = _positive(0.20)
    minimum_r_squared: float = _fraction(0.90)
    bootstrapped: bool = False


@dataclass(frozen=True, slots=True)
class ReferenceConfig(_Section):
    """Named reference calibrations. Li/Li⁺ is handled without calibration."""

    lithium_labels: tuple[str, ...] = ("Li/Li+", "Li+/Li", "Li/Li⁺")
    calibration_uncertainty_required: bool = True


@dataclass(frozen=True, slots=True)
class FcWeights(_Section):
    concentration: float = _nonnegative(0.35)
    blank: float = _nonnegative(0.25)
    pairing: float = _nonnegative(0.15)
    signal_quality: float = _nonnegative(0.10)
    repeatability: float = _nonnegative(0.10)
    scan_rate: float = _nonnegative(0.05)

    def __post_init__(self) -> None:
        _Section.__post_init__(self)
        if not any(getattr(self, item.name) > 0 for item in fields(self)):
            raise ValueError("at least one evidence weight must be positive")


@dataclass(frozen=True, slots=True)
class ScoringConfig(_Section):
    weights: FcWeights = FcWeights()
    level_caps: tuple[float, ...] = (0.55, 0.70, 0.88, 1.00)
    pass_threshold: float = _fraction(0.75)
    provisional_threshold: float = _fraction(0.45)
    ambiguity_margin: float = _fraction(0.08)
    gap_full_score: float = _positive(0.15)
    gap_minimum_score: float = _nonnegative(0.03)
    gap_floor_factor: float = _fraction(0.50)
    overlap_penalty: float = _fraction(0.50)
    quality_penalty: float = _fraction(0.50)
    spike_drift_factor: float = _fraction(0.70)
    reference_drift_factor: float = _fraction(0.70)

    def __post_init__(self) -> None:
        _Section.__post_init__(self)
        caps = self.level_caps
        if len(caps) != 4 or any(not 0 < cap <= 1 for cap in caps) or list(caps) != sorted(caps):
            raise ValueError("level_caps must be four increasing fractions in (0, 1]")
        if caps[0] >= self.pass_threshold:
            raise ValueError("Level 0 must not be able to reach the PASS threshold")
        if self.provisional_threshold >= self.pass_threshold:
            raise ValueError("provisional_threshold must be below pass_threshold")
        if self.gap_minimum_score >= self.gap_full_score:
            raise ValueError("gap_minimum_score must be below gap_full_score")


class PlotFormat(StrEnum):
    PNG = "png"
    SVG = "svg"
    PDF = "pdf"


@dataclass(frozen=True, slots=True)
class PlotConfig(_Section):
    """Figure export is opt-in: the report is the primary artifact."""

    enabled: bool = False
    formats: tuple[PlotFormat, ...] = (PlotFormat.PNG,)
    dpi: int = _positive(180)

    def __post_init__(self) -> None:
        _Section.__post_init__(self)
        if not self.formats or len(set(self.formats)) != len(self.formats):
            raise ValueError("plot formats must be nonempty and unique")


@dataclass(frozen=True, slots=True)
class FcConfig(_Section):
    """Complete, validated Fc analysis configuration."""

    mode: CurrentMode = CurrentMode.CURRENT_DENSITY
    metadata: ExperimentMetadata = ExperimentMetadata()
    preprocess: PreprocessConfig = PreprocessConfig()
    peaks: PeakConfig = PeakConfig()
    baseline: BaselineConfig = BaselineConfig()
    blank: BlankConfig = BlankConfig()
    pairing: PairConfig = PairConfig()
    concentration: ConcentrationConfig = ConcentrationConfig()
    scan_rate: ScanRateConfig = ScanRateConfig()
    reference: ReferenceConfig = ReferenceConfig()
    scoring: ScoringConfig = ScoringConfig()
    input: InputConfig = InputConfig()
    plotting: PlotConfig = PlotConfig()
    cycle_index: int | None = _nonnegative(None)
    prefer_second_cycle: bool = True
    default_temperature_k: float = _positive(298.15)
    default_fc_concentration_mm: float = _positive(1.0)
    additional_fc_concentration_mm: float = _positive(0.5)

    def __post_init__(self) -> None:
        _Section.__post_init__(self)
        if self.preprocess.max_sampling_gap_v <= self.preprocess.min_branch_span_v / 4:
            raise ValueError("the sampling-gap limit is implausibly small for the branch span")
        if self.baseline.cottrell_target_offset_v >= self.pairing.maximum_separation_v:
            raise ValueError("the Cottrell target must fall inside the pair search window")


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in mapping:
                raise ConstructorError(None, None, f"non-string or duplicate configuration key: {key!r}", key_node.start_mark)
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def load_fc_config(path: str | Path) -> FcConfig:
    """Load a YAML mapping. Omitted keys use dataclass defaults."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        contents = yaml.load(stream, Loader=_UniqueKeyLoader)
    return _checked({} if contents is None else contents, FcConfig, "FcConfig")

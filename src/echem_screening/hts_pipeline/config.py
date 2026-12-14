"""Validated configuration for the HTS dual-module pipeline.

All potentials are in volts, concentrations in millimolar and temperatures in
degrees Celsius unless a field name says otherwise. Every threshold is an
engineering default that has not been calibrated against real measurements and
is meant to be revised from evidence through the YAML configuration.
"""

from __future__ import annotations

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


class ExportFormat(StrEnum):
    """One row of the platform summary. Stage two consumes this."""

    PARQUET = "parquet"
    CSV = "csv"
    XLSX = "xlsx"
    JSON = "json"


class MissingParquet(StrEnum):
    """What to do when `pyarrow` is not installed and a Parquet export was asked for."""

    ERROR = "error"
    SKIP = "skip"


@dataclass(frozen=True, slots=True)
class ComparabilityConfig(_Section):
    """Thresholds for the calibration-readiness checks."""

    temperature_tolerance_c: float = _positive(2.0)
    qre_drift_hours: float = _positive(24.0)
    # A quasi-reference drifts, so a long gap between the AESW acquisition and the
    # Fc calibration is a warning rather than a fact. Labels are matched after the
    # same normalisation the Fc module uses for reference electrodes.
    qre_labels: tuple[str, ...] = ("QRE", "Ag wire", "Pt wire", "Li metal")
    # A working-electrode mismatch blocks calibration by default: the Fc couple
    # and the electrolyte decomposition were not measured on the same surface.
    block_on_working_electrode_mismatch: bool = True


@dataclass(frozen=True, slots=True)
class RoutingConfig(_Section):
    """Confidence and evidence thresholds that decide the pipeline status.

    Confidence values are on the 0–100 scale used by the AESW module. The Fc
    module reports 0–1; the port layer normalises it before routing sees it.
    """

    aesw_confidence_min: float = _nonnegative(75.0)
    fc_confidence_min: float = _nonnegative(75.0)
    method_disagreement_v: float = _positive(0.100)
    # A low evidence level alone never forces a retest: a Level 0/1 result that
    # the Fc module itself accepted as provisional stays in the provisional pool.
    retest_below_evidence_level: int | None = None
    # An out-of-range scan is a one-sided limit, not a failure, but it still
    # needs a wider acquisition before a window can be published.
    out_of_range_needs_retest: bool = True
    # A provisional result is usable but not publishable, so it is copied to the
    # review queue unless this is turned off.
    copy_provisional_to_review: bool = True
    # The same applies to a retest: the reviewer should see why the measurement
    # was sent back.
    copy_retest_to_review: bool = True

    def __post_init__(self) -> None:
        _Section.__post_init__(self)
        if self.aesw_confidence_min > 100 or self.fc_confidence_min > 100:
            raise ValueError("confidence thresholds are on a 0–100 scale")
        level = self.retest_below_evidence_level
        if level is not None and not 0 <= level <= 3:
            raise ValueError("retest_below_evidence_level must be between 0 and 3")


@dataclass(frozen=True, slots=True)
class CalibrationConfig(_Section):
    """How strictly a provisional internal standard may be used."""

    # A provisional midpoint is never written into the formal fields. This flag
    # only adds an explicit marker so a downstream reader can opt in knowingly.
    allow_provisional_as_formal: bool = False
    minimum_window_v: float = _nonnegative(0.0)


@dataclass(frozen=True, slots=True)
class ExportConfig(_Section):
    """Stage-two export options, validated now so the configuration file is stable."""

    formats: tuple[ExportFormat, ...] = (
        ExportFormat.PARQUET, ExportFormat.CSV, ExportFormat.XLSX, ExportFormat.JSON,
    )
    missing_parquet: MissingParquet = MissingParquet.ERROR
    modeling_ready_includes_provisional: bool = False

    def __post_init__(self) -> None:
        _Section.__post_init__(self)
        if not self.formats or len(set(self.formats)) != len(self.formats):
            raise ValueError("export formats must be nonempty and unique")


@dataclass(frozen=True, slots=True)
class HtsConfig(_Section):
    """Complete, validated pipeline configuration."""

    comparability: ComparabilityConfig = ComparabilityConfig()
    routing: RoutingConfig = RoutingConfig()
    calibration: CalibrationConfig = CalibrationConfig()
    export: ExportConfig = ExportConfig()
    pipeline_version: str = "0.1.0"


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in mapping:
                raise ConstructorError(
                    None, None, f"non-string or duplicate configuration key: {key!r}", key_node.start_mark,
                )
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def load_hts_config(path: str | Path) -> HtsConfig:
    """Load a YAML mapping. Omitted keys use dataclass defaults."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        contents = yaml.load(stream, Loader=_UniqueKeyLoader)
    return _checked({} if contents is None else contents, HtsConfig, "HtsConfig")

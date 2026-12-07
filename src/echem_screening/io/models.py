"""Canonical in-memory units: s, V, A, V/s, cm², and Ω."""

from dataclasses import dataclass, fields
from enum import StrEnum
from math import isfinite
from numbers import Real
from unicodedata import normalize

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.intp]


class IRCompensationStatus(StrEnum):
    UNKNOWN = "unknown"
    NONE = "none"
    PARTIAL = "partial"
    APPLIED = "applied"


class MetadataConflictError(ValueError):
    """Acquisition metadata and a supplied default disagree."""


def _reference_key(label: str) -> str:
    return " ".join(normalize("NFKC", label).casefold().split())


@dataclass(frozen=True, slots=True)
class ExperimentMetadata:
    scan_rate_v_s: float | None = None
    electrode_area_cm2: float | None = None
    reference_electrode: str | None = None
    ocp_v: float | None = None
    uncompensated_resistance_ohm: float | None = None
    ir_compensation_status: IRCompensationStatus | None = None

    def __post_init__(self) -> None:
        for name in ("scan_rate_v_s", "electrode_area_cm2", "ocp_v", "uncompensated_resistance_ohm"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            if name in {"scan_rate_v_s", "electrode_area_cm2"} and value <= 0:
                raise ValueError(f"{name} must be positive")
            if name == "uncompensated_resistance_ohm" and value < 0:
                raise ValueError(f"{name} must be nonnegative")
            object.__setattr__(self, name, float(value))

        reference = self.reference_electrode
        if reference is not None:
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError("reference_electrode must be a nonempty string")
            object.__setattr__(self, "reference_electrode", reference.strip())
        if self.ir_compensation_status is not None:
            object.__setattr__(
                self, "ir_compensation_status", IRCompensationStatus(self.ir_compensation_status)
            )

    def with_defaults(self, defaults: "ExperimentMetadata") -> "ExperimentMetadata":
        """Fill missing metadata, rejecting conflicts rather than silently overriding it."""
        values = {}
        for field in fields(self):
            measured = getattr(self, field.name)
            default = getattr(defaults, field.name)
            if measured is not None and default is not None:
                if field.name == "reference_electrode":
                    equal = _reference_key(measured) == _reference_key(default)
                elif isinstance(measured, float):
                    equal = np.isclose(measured, default, rtol=1e-8, atol=0.0)
                else:
                    equal = measured == default
                if not equal:
                    raise MetadataConflictError(f"data and configuration disagree on {field.name}")
            values[field.name] = measured if measured is not None else default
        return ExperimentMetadata(**values)


def _finite_vector(value: ArrayLike, name: str) -> FloatArray:
    source = np.asarray(value)
    if source.ndim != 1 or source.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a one-dimensional real numeric array")
    array = np.array(source, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains nonfinite samples")
    array.setflags(write=False)
    return array


@dataclass(frozen=True, slots=True, eq=False)
class ElectrochemData:
    """One acquisition in time order. Supply a separate object for each acquisition."""

    time_s: ArrayLike
    potential_v: ArrayLike
    current_a: ArrayLike
    cycle: ArrayLike | None = None
    metadata: ExperimentMetadata = ExperimentMetadata()

    def __post_init__(self) -> None:
        for name in ("time_s", "potential_v", "current_a"):
            object.__setattr__(self, name, _finite_vector(getattr(self, name), name))
        if not len(self.time_s) == len(self.potential_v) == len(self.current_a):
            raise ValueError("time_s, potential_v, and current_a must have the same length")
        if len(self.time_s) < 2:
            raise ValueError("at least two samples are required")
        if np.any(np.diff(self.time_s) <= 0):
            raise ValueError("time_s must be strictly increasing in acquisition order")
        if not isinstance(self.metadata, ExperimentMetadata):
            raise TypeError("metadata must be ExperimentMetadata")
        if self.cycle is None:
            return
        source = np.asarray(self.cycle)
        values = _finite_vector(source, "cycle")
        if (
            len(values) != len(self.time_s) or np.any(values != np.floor(values))
            or np.any(values < 0) or np.any(values >= min(2**53, np.iinfo(np.intp).max))
        ):
            raise ValueError("cycle must contain one nonnegative integer per sample")
        labels = values[np.r_[True, values[1:] != values[:-1]]]
        if len(np.unique(labels)) != len(labels):
            raise ValueError("each explicit cycle number must occupy one contiguous block")
        cycles = np.array(values, dtype=np.intp)
        cycles.setflags(write=False)
        object.__setattr__(self, "cycle", cycles)

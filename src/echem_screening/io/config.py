"""Format and integrity options for shared electrochemical file readers."""

from codecs import lookup
from dataclasses import dataclass, fields
from enum import StrEnum
from math import isfinite
from numbers import Integral, Real

from .units import InputUnits


class MissingPolicy(StrEnum):
    ERROR = "error"
    DROP = "drop"


@dataclass(frozen=True, slots=True)
class ColumnMapping:
    time: str | None = None
    potential: str | None = None
    current: str | None = None
    cycle: str | None = None
    scan_rate: str | None = None
    electrode_area: str | None = None
    reference_electrode: str | None = None
    ocp: str | None = None
    uncompensated_resistance: str | None = None
    ir_compensation_status: str | None = None

    def __post_init__(self) -> None:
        selected = set()
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"column mapping for {field.name} must be a nonempty string")
            value = value.strip()
            if value in selected:
                raise ValueError(f"multiple fields map to column {value!r}")
            selected.add(value)
            object.__setattr__(self, field.name, value)


@dataclass(frozen=True, slots=True)
class InputConfig:
    columns: ColumnMapping = ColumnMapping()
    units: InputUnits = InputUnits()
    delimiter: str | None = None
    encoding: str | None = None
    decimal: str = "."
    skip_rows: int = 0
    sheet: int | str = 0
    missing_policy: MissingPolicy = MissingPolicy.ERROR
    max_missing_fraction: float = 0.05

    def __post_init__(self) -> None:
        if not isinstance(self.columns, ColumnMapping) or not isinstance(self.units, InputUnits):
            raise ValueError("columns and units must be ColumnMapping and InputUnits")
        if self.delimiter is not None and self.delimiter != "whitespace" and (
            not isinstance(self.delimiter, str) or len(self.delimiter) != 1 or self.delimiter in '\n\r"\x00'
        ):
            raise ValueError("delimiter must be one character, 'whitespace', or null for automatic detection")
        if self.encoding is not None:
            try:
                lookup(self.encoding)
            except (LookupError, TypeError) as error:
                raise ValueError(f"unknown text encoding: {self.encoding!r}") from error
        if self.decimal not in (".", ","):
            raise ValueError("decimal must be '.' or ','")
        if isinstance(self.skip_rows, bool) or not isinstance(self.skip_rows, Integral) or self.skip_rows < 0:
            raise ValueError("skip_rows must be a nonnegative integer")
        if not (
            isinstance(self.sheet, str) and self.sheet.strip()
            or isinstance(self.sheet, Integral) and not isinstance(self.sheet, bool) and self.sheet >= 0
        ):
            raise ValueError("sheet must be a worksheet name or a zero-based index")
        if not isinstance(self.missing_policy, str):
            raise ValueError("missing_policy must be 'error' or 'drop'")
        object.__setattr__(self, "missing_policy", MissingPolicy(self.missing_policy))
        limit = self.max_missing_fraction
        if isinstance(limit, bool) or not isinstance(limit, Real) or not isfinite(limit) or not 0 <= limit < 1:
            raise ValueError("max_missing_fraction must be finite and in [0, 1)")

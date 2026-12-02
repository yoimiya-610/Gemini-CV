"""Read CSV, TXT and XLSX acquisitions into the shared in-memory data model."""

import csv
import io
import re
import shlex
from collections.abc import Iterable
from dataclasses import dataclass, replace
from numbers import Real
from pathlib import Path
from unicodedata import normalize
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

import numpy as np

from .config import InputConfig, MissingPolicy
from .models import ElectrochemData, ExperimentMetadata, FloatArray, _reference_key
from .units import CANONICAL_UNITS, METADATA_FIELDS, REQUIRED_FIELDS, unit_factor

SUPPORTED_SUFFIXES = frozenset({".csv", ".txt", ".xlsx"})
_ALIASES = {
    "time": {"time", "t", "elapsed time", "elapsed", "test time", "时间", "测试时间", "时间秒"},
    "potential": {"potential", "ewe", "e", "voltage", "working electrode potential", "we potential", "电位", "电压"},
    "current": {"current", "i", "we current", "working electrode current", "current we", "电流"},
    "cycle": {"cycle", "cycle index", "cycle number", "cycle no", "cycle nr", "cycle #", "循环", "圈数", "循环序号"},
    "scan_rate": {"scan rate", "sweep rate", "scan speed", "ν", "扫描速率", "扫速"},
    "electrode_area": {"electrode area", "working electrode area", "area", "电极面积", "工作电极面积"},
    "reference_electrode": {"reference electrode", "reference", "参比电极", "参比"},
    "ocp": {"ocp", "open circuit potential", "开路电位"},
    "uncompensated_resistance": {"uncompensated resistance", "ru", "solution resistance", "未补偿电阻", "未补偿溶液电阻"},
    "ir_compensation_status": {"ir compensation status", "ir compensation", "欧姆补偿状态", "ir补偿状态"},
}
_FIELD_BY_ALIAS = {alias: field for field, aliases in _ALIASES.items() for alias in aliases}
_NUMERIC_FIELDS = tuple(CANONICAL_UNITS)
_MISSING = frozenset({"", "na", "n/a", "nan", "null", "<na>", "--"})
_BRACKET_UNIT = re.compile(r"(.*?)[\[(]\s*([^()[\]]+?)\s*[\])]$")
_VOLTAGE_REFERENCE = re.compile(r"(\S+)\s+vs\.?\s+(.+)", re.IGNORECASE)
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", flags=re.ASCII)
_SLASH_UNIT = re.compile(r"[A-Za-zµμΩΩω0-9^²³·⋅.−_ /+-]+")


class DataReadError(ValueError):
    """A file or acquisition violates the electrochemical input contract."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class InputReport:
    source_path: Path
    file_format: str
    columns: dict[str, str]
    source_units: dict[str, str]
    input_rows: int
    source_rows: tuple[int, ...]
    dropped_source_rows: tuple[int, ...]
    delimiter: str | None = None
    encoding: str | None = None
    sheet: str | None = None
    warnings: tuple[str, ...] = ()

    @property
    def rows_retained(self) -> int:
        return len(self.source_rows)


@dataclass(frozen=True, slots=True, eq=False)
class ReadResult:
    data: ElectrochemData
    report: InputReport


@dataclass(frozen=True, slots=True)
class _Table:
    header: tuple[str, ...]
    rows: list[tuple[object, ...]]
    source_rows: tuple[int, ...]
    delimiter: str | None = None
    encoding: str | None = None
    sheet: str | None = None


def _name(text: str) -> str:
    return " ".join(normalize("NFKC", text).strip().strip("<>").casefold().replace("_", " ").split())


def _header_info(text: str) -> tuple[str | None, str | None]:
    text = normalize("NFKC", text).strip()
    normalized = _name(text)
    if normalized.startswith(("current density", "电流密度")):
        return None, None
    if (field := _FIELD_BY_ALIAS.get(normalized)) is not None:
        return field, None
    match = _BRACKET_UNIT.fullmatch(text)
    if match is not None:
        return _FIELD_BY_ALIAS.get(_name(match[1])), match[2]
    # 支持 Ewe/V、<I>/mA、potential_mV、scan_rate_V_s 等常见仪器列名。
    for boundary in reversed(tuple(re.finditer(r"[/_ ]", text))):
        field = _FIELD_BY_ALIAS.get(_name(text[:boundary.start()]))
        unit = text[boundary.end():].strip()
        if field in CANONICAL_UNITS and unit:
            return field, unit
    return None, None


def _select_columns(header: tuple[str, ...], config: InputConfig) -> dict[str, int]:
    selected = {}
    reserved = set()
    for field in _ALIASES:
        name = getattr(config.columns, field)
        if name is None:
            continue
        matches = [index for index, label in enumerate(header) if label == name]
        if not matches:
            raise DataReadError("MISSING_COLUMN", f"configured column {name!r} for {field} is absent")
        if len(matches) != 1:
            raise DataReadError("AMBIGUOUS_COLUMN", f"multiple columns are named {name!r} for {field}")
        selected[field] = matches[0]
        reserved.add(matches[0])

    candidates: dict[str, list[int]] = {field: [] for field in _ALIASES}
    for index, label in enumerate(header):
        if index not in reserved:
            field, _ = _header_info(label)
            if field is not None:
                candidates[field].append(index)
    for field in _ALIASES:
        if field in selected:
            continue
        matches = candidates[field]
        if len(matches) > 1:
            names = ", ".join(f"{header[i]!r} (column {i + 1})" for i in matches)
            raise DataReadError("AMBIGUOUS_COLUMN", f"multiple columns match {field}: {names}; configure input.columns")
        if matches:
            selected[field] = matches[0]
    missing = [field for field in REQUIRED_FIELDS if field not in selected]
    if missing:
        raise DataReadError("MISSING_COLUMN", f"required fields missing from the header: {', '.join(missing)}")
    return {field: selected[field] for field in _ALIASES if field in selected}


def _decode(path: Path, encoding: str | None) -> tuple[str, str]:
    raw = path.read_bytes()
    if encoding is not None:
        choices = (encoding,)
    elif raw.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        choices = ("utf-32",)
    elif raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        choices = ("utf-16",)
    elif raw.startswith(b"\xef\xbb\xbf"):
        choices = ("utf-8-sig",)
    else:
        choices = ("utf-8", "gb18030")
    for candidate in choices:
        try:
            text = raw.decode(candidate).removeprefix("\ufeff")
        except (UnicodeError, LookupError):
            continue
        if "\x00" not in text:
            return text, candidate
    raise DataReadError("INVALID_ENCODING", f"could not decode text using {', '.join(choices)}; configure input.encoding")


def _text_records(text: str, delimiter: str, row_offset: int) -> Iterable[tuple[int, tuple[str, ...]]]:
    if delimiter == "whitespace":
        for row, line in enumerate(io.StringIO(text, newline=None), start=row_offset + 1):
            if line.strip():
                try:
                    values = shlex.split(line, comments=False) if '"' in line or "'" in line else line.split()
                    yield row, tuple(values)
                except ValueError as error:
                    raise DataReadError("MALFORMED_ROW", f"malformed quoted field on line {row}: {error}") from error
        return
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    while True:
        row = row_offset + reader.line_num + 1
        try:
            values = next(reader)
        except StopIteration:
            return
        except csv.Error as error:
            raise DataReadError("MALFORMED_ROW", f"malformed quoted field on line {row}: {error}") from error
        if values and (len(values) > 1 or values[0].strip()):
            yield row, tuple(values)


def _whitespace_header(values: tuple[str, ...], config: InputConfig) -> tuple[str, ...]:
    explicit = {name for field in _ALIASES if (name := getattr(config.columns, field)) is not None}
    longest = max(len(label.split()) for label in (*_FIELD_BY_ALIAS, *explicit)) + 1
    tokens = []
    index = 0
    while index < len(values):
        start = index
        index += 1
        if values[start].startswith(("(", "[")):
            end_marker = ")" if values[start].startswith("(") else "]"
            while index < len(values) and not values[index - 1].endswith(end_marker):
                index += 1
        tokens.append(" ".join(values[start:index]))

    headers = []
    index = 0
    while index < len(tokens):
        stop = index + 1
        for end in range(min(index + longest, len(tokens)), index, -1):
            label = " ".join(tokens[index:end])
            if label in explicit or _name(label) in _FIELD_BY_ALIAS:
                stop = end
                break
        if stop < len(tokens) and tokens[stop].startswith(("(", "[")):
            stop += 1
        headers.append(" ".join(tokens[index:stop]))
        index = stop
    return tuple(headers)


def _suffix_unit(label: str, field: str) -> str | None:
    # Explicitly mapped instrument columns can have nonstandard names and a standard unit suffix.
    for separator in re.finditer(r"[/_ ]", label):
        candidate = label[separator.end():].strip()
        if candidate and _supports_unit(field, _voltage_reference(field, candidate)[0]):
            return candidate
    return None


def _supports_unit(field: str, unit: str | None) -> bool:
    if unit is None:
        return False
    try:
        unit_factor(field, unit)
    except ValueError:
        return False
    return True


def _voltage_reference(field: str | None, unit: str | None) -> tuple[str | None, str | None]:
    if field in {"potential", "ocp"} and unit and (match := _VOLTAGE_REFERENCE.fullmatch(unit)):
        return match[1], match[2].strip()
    return unit, None


def _guess_delimiter(text: str, config: InputConfig) -> str:
    best = None
    for delimiter in (",", "\t", ";", "|", "whitespace"):
        records = iter(_text_records(text, delimiter, config.skip_rows))
        try:
            _, header = next(records)
        except (StopIteration, DataReadError):
            continue
        if delimiter == "whitespace":
            header = _whitespace_header(header, config)
        if len(header) < 2:
            continue
        names = set(label.strip() for label in header)
        identified = set()
        for label in header:
            field, unit = _header_info(label)
            unit, _ = _voltage_reference(field, unit)
            if field in REQUIRED_FIELDS and (unit is None or _supports_unit(field, unit)):
                identified.add(field)
        recognizable = {field for field in REQUIRED_FIELDS if (
            getattr(config.columns, field) in names if getattr(config.columns, field) is not None else field in identified
        )}
        widths = []
        try:
            for _, values in records:
                widths.append(len(values))
                if len(widths) == 20:
                    break
        except DataReadError:
            pass
        agreements = sum(size == len(header) for size in widths)
        consistency = agreements / len(widths) if widths else 0.0
        score = (len(recognizable), consistency, len(header))
        if best is None or score > best[0]:
            best = (score, delimiter)
    if best is None:
        raise DataReadError("UNKNOWN_DELIMITER", "could not infer the delimiter from the header; configure input.delimiter")
    return best[1]


def _build_table(records: Iterable[tuple[int, tuple]], *, whitespace_config: InputConfig | None = None, **details) -> _Table:
    records = iter(records)
    try:
        _, header_cells = next(records)
    except StopIteration:
        raise DataReadError("EMPTY_FILE", "no header or data rows were found") from None
    header = tuple(str(cell).strip() if cell is not None else "" for cell in header_cells)
    if whitespace_config is not None:
        header = _whitespace_header(header, whitespace_config)
    rows = []
    source_rows = []
    for row, values in records:
        if len(values) > len(header):
            raise DataReadError("MALFORMED_ROW", f"row {row} has {len(values)} cells; the header has {len(header)} columns")
        rows.append(values + (None,) * (len(header) - len(values)))
        source_rows.append(row)
    if not rows:
        raise DataReadError("EMPTY_FILE", "the header is present but the acquisition has no data rows")
    return _Table(header, rows, tuple(source_rows), **details)


def _read_text(path: Path, config: InputConfig) -> _Table:
    text, encoding = _decode(path, config.encoding)
    if config.skip_rows:
        stream = io.StringIO(text, newline="")
        for _ in range(config.skip_rows):
            if not stream.readline():
                break
        text = stream.read()
    if not text.strip():
        raise DataReadError("EMPTY_FILE", "no header or data rows were found")
    delimiter = config.delimiter or _guess_delimiter(text, config)
    return _build_table(_text_records(text, delimiter, config.skip_rows), whitespace_config=config if delimiter == "whitespace" else None,
                        delimiter=delimiter, encoding=encoding)


def _read_xlsx(path: Path, config: InputConfig) -> _Table:
    from openpyxl import load_workbook
    from openpyxl.utils.exceptions import InvalidFileException

    try:
        workbook = load_workbook(path, read_only=True, data_only=True)
    except (InvalidFileException, BadZipFile, KeyError, ValueError, ParseError) as error:
        raise DataReadError("INVALID_WORKBOOK", f"cannot read the XLSX workbook: {error}") from error
    try:
        worksheets = workbook.worksheets
        names = [sheet.title for sheet in worksheets]
        try:
            index = names.index(config.sheet) if isinstance(config.sheet, str) else config.sheet
            sheet = worksheets[index]
        except (ValueError, IndexError) as error:
            raise DataReadError("INVALID_SHEET", f"worksheet {config.sheet!r} not found; available: {names}") from error
        # Recompute dimensions so incorrect worksheet metadata cannot hide data columns.
        sheet.reset_dimensions()
        rows = enumerate(sheet.iter_rows(min_row=config.skip_rows + 1, values_only=True), start=config.skip_rows + 1)
        return _build_table(_worksheet_records(rows), sheet=sheet.title)
    except (BadZipFile, ParseError) as error:
        raise DataReadError("INVALID_WORKBOOK", f"cannot read worksheet data: {error}") from error
    finally:
        workbook.close()


def _worksheet_records(rows: Iterable[tuple[int, tuple]]) -> Iterable[tuple[int, tuple]]:
    for row, values in rows:
        end = len(values)
        while end and values[end - 1] in (None, ""):
            end -= 1
        if end:
            yield row, values[:end]


def _unit_for(label: str, field: str, config: InputConfig) -> tuple[str, float, bool, str | None]:
    declared = getattr(config.units, field)
    detected_field, observed = _header_info(label)
    if detected_field not in (None, field) and observed is not None:
        raise DataReadError("UNIT_CONFLICT", f"column {label!r} has a unit declaration for {detected_field} and was mapped to {field}")
    if observed is None:
        match = _BRACKET_UNIT.fullmatch(normalize("NFKC", label))
        if match is not None:
            observed = match[2]
        elif detected_field is None:
            observed = _suffix_unit(label, field)
            if observed is None and "/" in label:
                suffix = label.split("/", 1)[1].strip()
                if _SLASH_UNIT.fullmatch(suffix):
                    observed = suffix
    observed, reference = _voltage_reference(field, observed)
    try:
        observed_factor = None if observed is None else unit_factor(field, observed)
        if declared is not None:
            factor = unit_factor(field, declared)
            if observed_factor is not None and observed_factor != factor:
                raise DataReadError("UNIT_CONFLICT", f"configured unit {declared!r} conflicts with {observed!r} in column {label!r}")
            return declared, factor, False, reference
        if observed_factor is not None:
            return observed, observed_factor, False, reference
    except ValueError as error:
        if isinstance(error, DataReadError):
            raise
        raise DataReadError("INVALID_UNIT", f"{error} (column {label!r})") from error
    return CANONICAL_UNITS[field], 1.0, field != "cycle", reference


def _is_missing(value: object) -> bool:
    return value is None or isinstance(value, str) and value.strip().casefold() in _MISSING


def _number(value: object, *, decimal: str) -> float:
    if isinstance(value, Real) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        text = value.strip().replace("\u2212", "-")
        if decimal == ",":
            if "." in text:
                raise ValueError("unexpected decimal point")
            text = text.replace(",", ".")
        if _NUMBER.fullmatch(text):
            return float(text)
    raise ValueError("expected a finite numeric value")


def _numeric_column(table: _Table, index: int, factor: float, config: InputConfig) -> FloatArray:
    output = np.full(len(table.rows), np.nan)
    for i, row in enumerate(table.rows):
        value = row[index]
        if _is_missing(value):
            continue
        try:
            converted = _number(value, decimal=config.decimal) * factor
            if not np.isfinite(converted):
                raise ValueError("converted value is nonfinite")
        except (OverflowError, ValueError) as error:
            raise DataReadError("INVALID_VALUE", f"row {table.source_rows[i]}, column {table.header[index]!r}: {error}") from error
        output[i] = converted
    return output


def _metadata(table: _Table, indices: dict[str, int], numeric: dict[str, FloatArray]) -> tuple[ExperimentMetadata, list[str]]:
    values = {}
    warnings = []
    for field, attribute in METADATA_FIELDS.items():
        if field not in indices:
            continue
        index = indices[field]
        if field in numeric:
            column = numeric[field]
            present = column[np.isfinite(column)]
            if len(present) and not np.all(np.isclose(present, present[0], rtol=1e-8, atol=0.0)):
                raise DataReadError("INCONSISTENT_METADATA", f"column {table.header[index]!r} varies within the acquisition")
            if len(present):
                values[attribute] = float(present[0])
                continue
        else:
            present = {}
            for row, cells in zip(table.source_rows, table.rows):
                cell = cells[index]
                if _is_missing(cell):
                    continue
                if not isinstance(cell, str):
                    raise DataReadError("INVALID_METADATA", f"row {row}, column {table.header[index]!r} must contain text")
                text = cell.strip()
                key = _reference_key(text) if field == "reference_electrode" else text.casefold()
                present.setdefault(key, text if field == "reference_electrode" else key)
            if len(present) > 1:
                raise DataReadError("INCONSISTENT_METADATA", f"column {table.header[index]!r} varies within the acquisition")
            if present:
                values[attribute] = next(iter(present.values()))
                continue
        warnings.append(f"METADATA_COLUMN_EMPTY: {field} has no supplied values in the file.")
    try:
        return ExperimentMetadata(**values), warnings
    except ValueError as error:
        raise DataReadError("INVALID_METADATA", str(error)) from error


def read_electrochem_file(file_path: str | Path, config: InputConfig = InputConfig()) -> ReadResult:
    """Read an acquisition and preserve unit decisions, dropped rows and source row mapping."""
    path = Path(file_path).absolute()
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise DataReadError("UNSUPPORTED_FORMAT", f"unsupported acquisition format {path.suffix!r}; expected CSV, TXT, or XLSX")
    try:
        table = _read_xlsx(path, config) if suffix == ".xlsx" else _read_text(path, config)
    except OSError as error:
        raise DataReadError("FILE_IO", str(error)) from error
    indices = _select_columns(table.header, config)
    source_units = {}
    numeric = {}
    assumed = []
    references = {}
    for field in _NUMERIC_FIELDS:
        if field not in indices:
            continue
        index = indices[field]
        unit, factor, implicit, reference = _unit_for(table.header[index], field, config)
        source_units[field] = unit
        numeric[field] = _numeric_column(table, index, factor, config)
        if implicit:
            assumed.append(f"{field}={unit}")
        if reference is not None:
            references[field] = reference
    metadata, warnings = _metadata(table, indices, numeric)
    measured_reference = metadata.reference_electrode or references.get("potential")
    if measured_reference is not None:
        for field, reference in references.items():
            if _reference_key(measured_reference) != _reference_key(reference):
                raise DataReadError("METADATA_CONFLICT", f"{field} header reference {reference!r} disagrees with {measured_reference!r}")
        if metadata.reference_electrode is None:
            metadata = replace(metadata, reference_electrode=measured_reference)
    if assumed:
        warnings.append(f"INPUT_UNITS_DEFAULTED: unitless column headers use canonical units ({', '.join(assumed)}).")

    if "cycle" in numeric and np.all(np.isnan(numeric["cycle"])):
        del numeric["cycle"]
        warnings.append("CYCLE_COLUMN_EMPTY: cycle numbers will be inferred from the scan.")
    sample_fields = (*REQUIRED_FIELDS, "cycle") if "cycle" in numeric else REQUIRED_FIELDS
    missing = np.logical_or.reduce([~np.isfinite(numeric[field]) for field in sample_fields])
    dropped = tuple(table.source_rows[i] for i in np.flatnonzero(missing))
    if dropped:
        if config.missing_policy is MissingPolicy.ERROR:
            first = int(np.flatnonzero(missing)[0])
            fields = ", ".join(field for field in sample_fields if np.isnan(numeric[field][first]))
            raise DataReadError("MISSING_DATA", f"row {dropped[0]} is missing {fields}; {len(dropped)} sample row(s) are incomplete")
        if len(dropped) / len(table.rows) > config.max_missing_fraction:
            raise DataReadError("TOO_MUCH_MISSING_DATA", f"{len(dropped)}/{len(table.rows)} incomplete sample rows exceed max_missing_fraction")
        warnings.append(f"MISSING_ROWS_DROPPED: {len(dropped)}/{len(table.rows)} incomplete sample rows were dropped.")

    retained = ~missing
    arrays = {field: numeric[field][retained] for field in sample_fields}
    try:
        data = ElectrochemData(arrays["time"], arrays["potential"], arrays["current"], arrays.get("cycle"), metadata)
    except ValueError as error:
        raise DataReadError("INVALID_ACQUISITION", str(error)) from error
    report = InputReport(
        path, suffix[1:], {field: table.header[i] for field, i in indices.items()}, source_units,
        len(table.rows), tuple(row for row, kept in zip(table.source_rows, retained) if kept), dropped,
        table.delimiter, table.encoding, table.sheet, tuple(warnings),
    )
    return ReadResult(data, report)

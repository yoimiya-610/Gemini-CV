"""Manifest parsing for the HTS pipeline.

CSV, JSON and YAML manifests share one schema and one validator. A row is
associated with its formulation only through the declared `formulation_id`; the
file name is never consulted. Relative paths resolve against the manifest's own
directory and may not escape it.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from yaml.constructor import ConstructorError

from .models import Manifest, ManifestEntry, ManifestError, MeasurementRole

FORMATS = frozenset({".csv", ".json", ".yaml", ".yml"})

# A row must carry everything the comparability gate needs. Optional fields are
# accepted but never inferred.
REQUIRED = (
    "file_path", "formulation_id", "sample_id", "batch_id", "measurement_role",
    "reference_electrode", "working_electrode", "temperature_c", "measurement_timestamp",
)
OPTIONAL = (
    "fc_concentration_mm", "calibration_group_id", "electrode_area_cm2", "scan_rate_v_s",
    "aesw_boundary_sigma_v",
    "reference_calibration_potential_vs_li_v", "reference_calibration_uncertainty_v",
    "reference_calibration_basis",
)
COLUMNS = frozenset(REQUIRED) | frozenset(OPTIONAL)

_TRUE = frozenset({"1", "true", "yes", "y"})


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in mapping:
                raise ConstructorError(
                    None, None, f"non-string or duplicate manifest key: {key!r}", key_node.start_mark,
                )
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def load_manifest(path: str | Path) -> Manifest:
    """Parse a manifest without reading any acquisition file."""
    location = Path(path)
    suffix = location.suffix.lower()
    if suffix not in FORMATS:
        raise ManifestError("HTS_MANIFEST_FORMAT", f"unsupported manifest format: {location.suffix or '(none)'}")
    try:
        text = location.read_text(encoding="utf-8-sig")
    except OSError as error:
        raise ManifestError("HTS_MANIFEST_UNREADABLE", f"cannot read {location}: {error}") from error

    top_level: dict = {}
    try:
        if suffix == ".csv":
            rows = _csv_rows(text, location)
        elif suffix == ".json":
            rows, top_level = _document_rows(json.loads(text), location)
        else:
            rows, top_level = _document_rows(yaml.load(text, Loader=_UniqueKeyLoader), location)
    except json.JSONDecodeError as error:
        raise ManifestError("HTS_MANIFEST_INVALID", f"{location} is not valid JSON: {error}") from error
    except yaml.YAMLError as error:
        raise ManifestError("HTS_MANIFEST_INVALID", f"{location} is not valid YAML: {error}") from error

    directory = location.resolve().parent
    entries = tuple(
        _entry(row, position, directory, location) for position, row in enumerate(rows, start=1)
    )
    batches = {item.batch_id for item in entries}

    # Extract optional top-level reference calibration (shared across all formulations).
    ref_cal_pot = top_level.get("reference_calibration_potential_vs_li_v")
    ref_cal_unc = top_level.get("reference_calibration_uncertainty_v")
    ref_cal_basis = top_level.get("reference_calibration_basis")
    if ref_cal_pot is not None:
        ref_cal_pot = _number(ref_cal_pot, "reference_calibration_potential_vs_li_v", str(location))
    if ref_cal_unc is not None:
        ref_cal_unc = _number(ref_cal_unc, "reference_calibration_uncertainty_v", str(location))
    if ref_cal_basis is not None and not isinstance(ref_cal_basis, str):
        raise ManifestError("HTS_MANIFEST_INVALID", f"{location}.reference_calibration_basis must be a string")

    return Manifest(
        location.resolve(), entries, batches.pop() if len(batches) == 1 else None,
        reference_calibration_potential_vs_li_v=ref_cal_pot,
        reference_calibration_uncertainty_v=ref_cal_unc,
        reference_calibration_basis=ref_cal_basis,
    )


def _csv_rows(text: str, location: Path) -> list[dict]:
    reader = csv.DictReader(text.splitlines())
    if reader.fieldnames is None:
        raise ManifestError("HTS_MANIFEST_INVALID", f"{location} has no header row")
    unknown = [name for name in reader.fieldnames if name not in COLUMNS]
    if unknown:
        raise ManifestError(
            "HTS_MANIFEST_INVALID", f"unknown column(s) in {location.name}: {', '.join(sorted(unknown))}",
        )
    rows = []
    for position, row in enumerate(reader, start=2):
        cleaned = {key: value for key, value in row.items() if value not in (None, "")}
        rows.append(cleaned)
        rows[-1]["__line__"] = position
    if not rows:
        raise ManifestError("HTS_MANIFEST_EMPTY", f"{location} declares no acquisitions")
    return rows


def _document_rows(document: Any, location: Path) -> tuple[list[dict], dict]:
    top_level = document if isinstance(document, dict) else {}
    if isinstance(document, dict) and "entries" in document:
        document = document["entries"]
    if not isinstance(document, list) or not document:
        raise ManifestError("HTS_MANIFEST_INVALID", f"{location} must contain a nonempty list of entries")
    rows = []
    for position, item in enumerate(document, start=1):
        if not isinstance(item, dict):
            raise ManifestError("HTS_MANIFEST_INVALID", f"entry {position} of {location.name} is not a mapping")
        unknown = set(item) - COLUMNS
        if unknown:
            raise ManifestError(
                "HTS_MANIFEST_INVALID",
                f"unknown key(s) in entry {position}: {', '.join(sorted(map(str, unknown)))}",
            )
        rows.append(dict(item))
    return rows, top_level


def _required(row: dict, name: str, where: str) -> Any:
    if name not in row or row[name] in (None, ""):
        raise ManifestError("HTS_MANIFEST_MISSING_FIELD", f"{where} is missing required field {name}")
    return row[name]


def _number(value: Any, name: str, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ManifestError("HTS_MANIFEST_INVALID", f"{where}.{name} must be a number")
    try:
        return float(value)
    except ValueError as error:
        raise ManifestError("HTS_MANIFEST_INVALID", f"{where}.{name} is not a number: {value!r}") from error


def _timestamp(value: Any, where: str) -> datetime:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not value.strip():
        raise ManifestError("HTS_MANIFEST_INVALID", f"{where}.measurement_timestamp must be an ISO 8601 string")
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError as error:
        raise ManifestError(
            "HTS_MANIFEST_INVALID", f"{where}.measurement_timestamp is not ISO 8601: {value!r}",
        ) from error


def _resolve(relative: str, directory: Path, where: str) -> Path:
    """Resolve a manifest path against the manifest directory, refusing escapes."""
    candidate = Path(relative)
    if candidate.is_absolute():
        raise ManifestError(
            "HTS_MANIFEST_PATH", f"{where}.file_path must be relative to the manifest directory",
        )
    resolved = (directory / candidate).resolve()
    if not resolved.is_relative_to(directory):
        raise ManifestError("HTS_MANIFEST_PATH", f"{where}.file_path escapes the manifest directory: {relative}")
    return resolved


def _entry(row: dict, position: int, directory: Path, location: Path) -> ManifestEntry:
    where = f"{location.name}#{row.get('__line__', position)}"
    missing = [name for name in REQUIRED if name not in row or row[name] in (None, "")]
    if missing:
        raise ManifestError(
            "HTS_MANIFEST_MISSING_FIELD", f"{where} is missing required field(s): {', '.join(missing)}",
        )

    role_text = str(_required(row, "measurement_role", where)).strip()
    try:
        role = MeasurementRole(role_text)
    except ValueError as error:
        raise ManifestError("HTS_MANIFEST_INVALID", f"{where}.measurement_role is not recognised: {role_text!r}") from error

    concentration = row.get("fc_concentration_mm")
    concentration = None if concentration in (None, "") else _number(concentration, "fc_concentration_mm", where)
    _check_concentration(role, concentration, where)

    optional = {}
    for name in ("electrode_area_cm2", "scan_rate_v_s", "aesw_boundary_sigma_v",
                 "reference_calibration_potential_vs_li_v", "reference_calibration_uncertainty_v"):
        value = row.get(name)
        if value not in (None, ""):
            optional[name] = _number(value, name, where)
    group = row.get("calibration_group_id")
    if group not in (None, ""):
        if not isinstance(group, str) or not str(group).strip():
            raise ManifestError("HTS_MANIFEST_INVALID", f"{where}.calibration_group_id must be a nonempty string")
        optional["calibration_group_id"] = str(group).strip()
    basis = row.get("reference_calibration_basis")
    if basis not in (None, ""):
        if not isinstance(basis, str) or not basis.strip():
            raise ManifestError("HTS_MANIFEST_INVALID", f"{where}.reference_calibration_basis must be a nonempty string")
        optional["reference_calibration_basis"] = basis.strip()

    resolved_path = _resolve(str(row["file_path"]).strip(), directory, where)
    try:
        return ManifestEntry(
            file_path=resolved_path,
            formulation_id=str(row["formulation_id"]),
            sample_id=str(row["sample_id"]),
            batch_id=str(row["batch_id"]),
            measurement_role=role,
            reference_electrode=str(row["reference_electrode"]),
            working_electrode=str(row["working_electrode"]),
            temperature_c=_number(row["temperature_c"], "temperature_c", where),
            measurement_timestamp=_timestamp(row["measurement_timestamp"], where),
            fc_concentration_mm=concentration,
            source_row=position,
            **optional,
        )
    except (TypeError, ValueError) as error:
        raise ManifestError("HTS_MANIFEST_INVALID", f"{where}: {error}") from error


def _check_concentration(role: MeasurementRole, concentration: float | None, where: str) -> None:
    """The role fixes what the Fc content of a row may be."""
    if role is MeasurementRole.FC_SPIKED:
        if concentration is None or concentration <= 0:
            raise ManifestError(
                "HTS_MANIFEST_CONCENTRATION", f"{where}: a spiked Fc row requires fc_concentration_mm > 0",
            )
    elif role is MeasurementRole.FC_BLANK:
        if concentration is None or concentration != 0:
            raise ManifestError(
                "HTS_MANIFEST_CONCENTRATION", f"{where}: a blank Fc row requires fc_concentration_mm = 0",
            )
    elif concentration is not None and concentration != 0:
        raise ManifestError(
            "HTS_MANIFEST_CONCENTRATION",
            f"{where}: an AESW row must not carry ferrocene (fc_concentration_mm must be 0 or omitted)",
        )

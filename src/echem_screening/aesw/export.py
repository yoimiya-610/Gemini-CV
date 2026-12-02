"""Strict JSON and tabular reports for completed AESW analyses."""

import csv
import json
import logging
import shutil
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass
from enum import StrEnum
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..io import InputReport
from ..io._paths import PublicationRecoveryError, atomic_output_path, check_output_path, publish_output_group
from .batch import BatchItem, BatchResult, FileError, _analyze_items, _batch_paths
from .config import AESWConfig
from .figures import export_esw_plots
from .models import AESWResult, Boundary, BranchResult, PeakFeatures, QualityScore, ReactionEvent, StabilityWindow, Status

SCHEMA_VERSION = "1.0"
_LOGGER = logging.getLogger(__name__)
WINDOW_FIELDS = ("E_red_first", "E_ox_first", "E_red_sustained", "E_ox_sustained", "ESW_first", "ESW_sustained")
_BOUNDARY_KEYS = ("status", "candidate_v", "limit_operator", "limit_v", "reason")
SUMMARY_COLUMNS = (
    "sample", "source_path", "status", "confidence_score", "confidence_basis", "reference_electrode",
    "mode", "signal_unit", "charge_unit", "report_cycle", *WINDOW_FIELDS, "first_window_reason", "sustained_window_reason",
    *(f"{side}_{key}" for side in WINDOW_FIELDS[:4] for key in _BOUNDARY_KEYS),
    "scan_rate_v_s", "electrode_area_cm2", "ocp_v", "uncompensated_resistance_ohm", "ir_compensation_status",
    "input_rows", "rows_retained", "dropped_rows", "local_peak_event_count", "warnings", "recommended_action",
    "error_code", "error_type", "error_message", "export_stage", "report_directory", "figures",
)
_BRANCH_COLUMNS = ("cycle", "branch_index", "direction")
_PEAK_COLUMNS = ("event_index", "peak_index", "classification", "signal_unit", "charge_unit", "source_row",
                 *(field.name for field in fields(PeakFeatures)))
_DETAIL_COLUMNS = {
    "cycles": ("cycle", *WINDOW_FIELDS, "first_window_reason", "sustained_window_reason", "warnings"),
    "branches": (*_BRANCH_COLUMNS, "status", "first_potential_v", "sustained_potential_v",
                 *(f"{scope}_{key}" for scope in ("first", "sustained") for key in _BOUNDARY_KEYS)),
    "methods": (*_BRANCH_COLUMNS, "scope", "method", "status", "potential_v", "reason", "effective_threshold", "threshold_unit"),
    "events": (*_BRANCH_COLUMNS, "index", "classification", "onset_v", "wall_onset_candidate_v", "charge", "signal_unit", "charge_unit", "peak_count"),
    "peaks": (*_BRANCH_COLUMNS, *_PEAK_COLUMNS),
    "quality": ("scope", *_BRANCH_COLUMNS, "score", "basis", "name", "fraction", "max_points", "points", "reason"),
    "sensitivity": (*_BRANCH_COLUMNS, "threshold", "unit", "effective_threshold", "method_a_potential_v", "method_a_status"),
    "cycle_comparisons": ("initial_cycle", "later_cycle", "direction", "comparable", "reason", "first_width_change_v", "sustained_width_change_v"),
    "config": ("parameter", "value"),
    "input": ("file_format", "input_rows", "rows_retained", "dropped_source_rows", "delimiter", "encoding", "sheet"),
}


class ExportFormat(StrEnum):
    JSON = "json"
    CSV = "csv"
    XLSX = "xlsx"


def _plain(value):
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float):
        return value if isfinite(value) else None
    if is_dataclass(value):
        return {field.name: _plain(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {_plain(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _input_details(report: InputReport | None) -> dict | None:
    if report is None:
        return None
    details = {field.name: _plain(getattr(report, field.name)) for field in fields(report) if field.name != "source_rows"}
    return details | {"rows_retained": report.rows_retained}


def _window_values(first: StabilityWindow, sustained: StabilityWindow) -> dict:
    return dict(zip(WINDOW_FIELDS, (
        first.reduction.potential_v if first.reduction else None,
        first.oxidation.potential_v if first.oxidation else None,
        sustained.reduction.potential_v if sustained.reduction else None,
        sustained.oxidation.potential_v if sustained.oxidation else None, first.width_v, sustained.width_v,
    )))


def _branch_info(branch: BranchResult) -> dict:
    raw, prepared = branch.raw, branch.prepared
    preparation = None
    if prepared is not None:
        preparation = {key: _plain(getattr(prepared, key)) for key in (
            "resampled", "smoothing_points", "smoothing_width_v", "max_sampling_gap_v",
            "discarded_fraction", "measured_scan_rate_v_s", "background_fit",
        )}
        preparation["grid_points"] = len(prepared.potential_v)
    return {
        "branch_index": raw.branch_index, "cycle": raw.cycle, "direction": raw.direction.value,
        "index_in_cycle": raw.index_in_cycle, "cycle_inferred": raw.cycle_inferred,
        "raw_sample_count": len(raw.time_s), "raw_start_index": int(raw.raw_indices[0]),
        "raw_end_index": int(raw.raw_indices[-1]),
        "potential_start_v": float(raw.potential_v[0]), "potential_end_v": float(raw.potential_v[-1]),
        "preprocessing": preparation, "status": branch.status.value, "warnings": list(branch.warnings),
    }


def _event_details(event: ReactionEvent, report: InputReport | None) -> dict:
    data = _plain(event)
    peaks = [*data["peaks"], *(item["peak"] for item in data["overlaps"])]
    for peak in peaks:
        peak["source_row"] = report.source_rows[peak["raw_index"]] if report is not None else None
    return data


def _branch_details(branch: BranchResult, report: InputReport | None) -> dict:
    details = _branch_info(branch) | {key: _plain(getattr(branch, key)) for key in (
        "first", "sustained", "method_results", "first_method_results", "sustained_method_results", "sensitivity",
    )}
    return details | {"events": [_event_details(event, report) for event in branch.events]}


def _result_document(result: AESWResult, source: Path | None) -> dict:
    details = {key: _plain(getattr(result, key)) for key in (
        "status", "confidence_score", "first_window", "sustained_window", "method_results",
        "warnings", "recommended_action", "reference_electrode", "analysis_config", "metadata", "mode",
        "signal_unit", "charge_unit", "report_cycle", "cycle_comparisons",
    )}
    details["input_report"] = _input_details(result.input_report)
    details["local_peaks"] = [_event_details(event, result.input_report) for event in result.local_peaks]
    details["cycles"] = [{
        "cycle": cycle.cycle, "oxidation_branch_index": cycle.oxidation_branch_index,
        "reduction_branch_index": cycle.reduction_branch_index, "first_window": _plain(cycle.first_window),
        "sustained_window": _plain(cycle.sustained_window), "warnings": list(cycle.warnings),
        "branches": [_branch_details(branch, result.input_report) for branch in cycle.branches],
    } for cycle in result.cycles]
    return {"schema_version": SCHEMA_VERSION} | _identity(source) | {
        name: getattr(result, name) for name in WINDOW_FIELDS
    } | details


def _identity(source: Path | None) -> dict:
    return {"sample": source.name if source is not None else None, "source_path": str(source) if source is not None else None}


def _boundary_summary(boundary: Boundary | None) -> dict:
    if boundary is None:
        return dict.fromkeys(_BOUNDARY_KEYS)
    limit = boundary.limit
    return {"status": boundary.status, "candidate_v": boundary.candidate_v, "limit_operator": limit.operator if limit else None,
            "limit_v": limit.potential_v if limit else None, "reason": boundary.reason}


def _result_summary(result: AESWResult, source: Path | None) -> dict:
    summary = _identity(source) | {name: getattr(result, name) for name in WINDOW_FIELDS} | {
        "status": result.status, "confidence_score": result.confidence_score.score,
        "confidence_basis": result.confidence_score.basis, "reference_electrode": result.reference_electrode,
        "mode": result.mode, "signal_unit": result.signal_unit, "charge_unit": result.charge_unit,
        "report_cycle": result.report_cycle, "first_window_reason": result.first_window.reason,
        "sustained_window_reason": result.sustained_window.reason, "local_peak_event_count": len(result.local_peaks),
        "warnings": result.warnings, "recommended_action": result.recommended_action,
    } | _plain(result.metadata)
    for name, boundary in zip(WINDOW_FIELDS, (result.first_window.reduction, result.first_window.oxidation,
                                             result.sustained_window.reduction, result.sustained_window.oxidation)):
        summary.update({f"{name}_{key}": value for key, value in _boundary_summary(boundary).items()})
    if (report := result.input_report) is not None:
        summary.update(input_rows=report.input_rows, rows_retained=report.rows_retained, dropped_rows=len(report.dropped_source_rows))
    return summary


def _error_summary(source: Path, error: FileError) -> dict:
    return _identity(source) | {"status": "FAIL", "error_code": error.code,
                                "error_type": error.exception_type, "error_message": error.message}


def _flatten(row: dict, *, prefix: str = "") -> dict:
    output = {}
    for name, value in row.items():
        column = f"{prefix}{name}"
        if isinstance(value, dict):
            output.update(_flatten(value, prefix=f"{column}."))
        else:
            output[column] = value
    return output


def _quality_rows(quality: QualityScore | None, identity: dict) -> Iterator[dict]:
    if quality is not None:
        for component in quality.components:
            yield identity | {"score": quality.score, "basis": quality.basis} | _plain(component)


def _config_rows(config: AESWConfig) -> list[dict]:
    return [{"parameter": key, "value": value} for key, value in _flatten(_plain(config)).items()]


def _sample_tables(result: AESWResult, source: Path | None) -> dict[str, list[dict]]:
    tables: dict[str, list[dict]] = {key: [] for key in ("summary", *_DETAIL_COLUMNS)}
    identity = _identity(source)
    tables["summary"].append(_result_summary(result, source))
    tables["quality"].extend(_quality_rows(result.confidence_score, {"scope": "sample"}))
    for cycle in result.cycles:
        tables["cycles"].append({"cycle": cycle.cycle} | _window_values(cycle.first_window, cycle.sustained_window) | {
            "first_window_reason": cycle.first_window.reason, "sustained_window_reason": cycle.sustained_window.reason,
            "warnings": cycle.warnings,
        })
        for branch in cycle.branches:
            _branch_tables(tables, branch, result.input_report)
    for comparison in result.cycle_comparisons:
        data = _plain(comparison)
        directions = data.pop("directions")
        tables["cycle_comparisons"].extend(data | direction for direction in directions)
    tables["config"] = _config_rows(result.analysis_config)
    if (details := _input_details(result.input_report)) is not None:
        tables["input"].append(details)
    for key, rows in tables.items():
        if key != "summary":
            tables[key] = [identity | _flatten(row) for row in rows]
    return tables


def _branch_tables(tables: dict[str, list[dict]], branch: BranchResult, report: InputReport | None) -> None:
    identity = {"cycle": branch.raw.cycle, "branch_index": branch.raw.branch_index, "direction": branch.raw.direction}
    boundaries = {}
    for name in ("first", "sustained"):
        boundary = getattr(branch, name)
        boundaries[f"{name}_potential_v"] = boundary.potential_v
        boundaries.update({f"{name}_{key}": value for key, value in _boundary_summary(boundary).items()})
    tables["branches"].append(_branch_info(branch) | boundaries)
    for name, methods in (("scan", branch.method_results), ("first", branch.first_method_results),
                          ("sustained", branch.sustained_method_results)):
        tables["methods"].extend(identity | {"scope": name} | _plain(method) for method in methods.values())
    for name in ("first", "sustained"):
        tables["quality"].extend(_quality_rows(getattr(branch, name).confidence_score, identity | {"scope": name}))
    for event in branch.events:
        event_data = _event_details(event, report)
        peaks = event_data.pop("peaks")
        tables["events"].append(event_data | {"peak_count": len(peaks)})
        for index, peak in enumerate(peaks):
            tables["peaks"].append(identity | {
                "event_index": event.index, "peak_index": index, "classification": event.classification,
                "signal_unit": event.signal_unit, "charge_unit": event.charge_unit,
            } | peak)
    for alternative in branch.sensitivity:
        tables["sensitivity"].append(identity | {"threshold": alternative.threshold, "unit": alternative.unit,
            "effective_threshold": alternative.method_a.effective_threshold,
            "method_a_potential_v": alternative.method_a.potential_v, "method_a_status": alternative.method_a.status,
            "first": _plain(alternative.first), "sustained": _plain(alternative.sustained)})


def _json(path: Path, contents) -> None:
    with atomic_output_path(path) as temporary, temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(_plain(contents), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _cell(value):
    value = _plain(value)
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) if isinstance(value, (list, dict)) else value


def _columns(name: str, rows: list[dict]) -> tuple[str, ...]:
    defaults = SUMMARY_COLUMNS if name in {"summary", "errors"} else ("sample", "source_path", *_DETAIL_COLUMNS[name])
    return tuple(dict.fromkeys((*defaults, *(key for row in rows for key in row))))


def _csv_cell(value):
    cell = _cell(value)
    if isinstance(cell, str) and cell.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + cell
    return cell


def _csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with atomic_output_path(path) as temporary, temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows([_csv_cell(row.get(column)) for column in columns] for row in rows)


def _xlsx(path: Path, tables: dict[str, list[dict]]) -> None:
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    workbook = Workbook(write_only=True)
    try:
        for name, rows in tables.items():
            sheet = workbook.create_sheet(name)
            sheet.freeze_panes = "A2"
            columns = _columns(name, rows)
            sheet.append(columns)
            for row in rows:
                cells = []
                for column in columns:
                    value = _cell(row.get(column))
                    if isinstance(value, str):
                        text = ILLEGAL_CHARACTERS_RE.sub(lambda control: f"\\u{ord(control[0]):04x}", value)
                        if len(text) > 32_767:
                            text = text[:32_700] + " … [Excel cell limit; full field in JSON/CSV]"
                        cell = WriteOnlyCell(sheet, value=text)
                        cell.data_type = "s"
                        cells.append(cell)
                    else:
                        cells.append(value)
                sheet.append(cells)
        with atomic_output_path(path) as temporary:
            workbook.save(temporary)
    finally:
        workbook.close()


def _formats(formats: Iterable[str | ExportFormat]) -> tuple[ExportFormat, ...]:
    if isinstance(formats, str):
        formats = (formats,)
    selected = tuple(dict.fromkeys(ExportFormat(value) for value in formats))
    if not selected:
        raise ValueError("select at least one export format")
    return selected


def _write_report(directory: Path, basename: str, formats: tuple[ExportFormat, ...], document: dict | None,
                  tables: dict[str, list[dict]] | None) -> tuple[Path, ...]:
    artifacts = []
    for export_format in formats:
        path = directory / f"{basename}.{export_format.value}"
        if export_format is ExportFormat.JSON:
            assert document is not None
            _json(path, document)
        elif export_format is ExportFormat.XLSX:
            assert tables is not None
            _xlsx(path, tables)
        else:
            assert tables is not None
            _csv(path, _columns("summary", tables["summary"]), tables["summary"])
            for name, rows in tables.items():
                if name != "summary":
                    detail = directory / f"{name}.csv"
                    _csv(detail, _columns(name, rows), rows)
                    artifacts.append(detail)
        artifacts.append(path)
    return tuple(artifacts)


def _report_paths(directory: Path, basename: str, formats: tuple[ExportFormat, ...], details: Iterable[str]) -> tuple[Path, ...]:
    paths = tuple(directory / f"{basename}.{fmt.value}" for fmt in formats)
    return paths + tuple(directory / f"{name}.csv" for name in details) if ExportFormat.CSV in formats else paths


@contextmanager
def _staged_report(directory: Path) -> Iterator[Path]:
    resolved = directory.resolve()
    parent = resolved if resolved.is_dir() else resolved.parent
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".aesw-", dir=parent) as staging:
        yield Path(staging)


class _SampleExportError(RuntimeError):
    def __init__(self, stage: str, error: Exception):
        super().__init__(str(error) or type(error).__name__)
        self.stage = stage
        self.original = error


def export_esw_result(result: AESWResult, output_directory: str | Path,
                      formats: Iterable[str | ExportFormat] = tuple(ExportFormat), *,
                      protected_paths: Iterable[Path] = ()) -> tuple[Path, ...]:
    """Write sample reports and configured diagnostic figures, returning their paths."""
    selected = _formats(formats)
    source = result.input_report.source_path if result.input_report is not None else None
    directory = Path(output_directory)
    protected = {path.resolve() for path in protected_paths}
    if source is not None:
        _check_sample_destination(source, directory)
        protected.add(source.resolve())
    for path in _report_paths(directory, "report", selected, _DETAIL_COLUMNS):
        check_output_path(path, protected)
    document = _result_document(result, source) if ExportFormat.JSON in selected else None
    tables = _sample_tables(result, source) if any(option is not ExportFormat.JSON for option in selected) else None
    with _staged_report(directory) as stage:
        step = "figures"
        try:
            figures = export_esw_plots(result, stage / "figures") if result.analysis_config.plotting.enabled else ()
            links = [path.relative_to(stage).as_posix() for path in figures]
            for relative in links:
                check_output_path(directory / relative, protected)
            step = "report"
            if document is not None:
                document["figures"] = links
            if tables is not None:
                tables["summary"][0]["figures"] = links
            reports = _write_report(stage, "report", selected, document, tables)
            step = "publication"
            publish_output_group(stage, directory, (*figures, *reports), protected)
            return tuple(directory / path.relative_to(stage) for path in (*reports, *figures))
        except Exception as error:
            raise _SampleExportError(step, error) from error


def _check_sample_destination(source: Path, output: Path) -> None:
    target, acquisition = output.resolve(), source.resolve()
    if target in {acquisition, acquisition.parent}:
        raise ValueError("use a separate report directory for the acquisition")


def _export_error(item: BatchItem, directory: Path, formats: tuple[ExportFormat, ...], config: AESWConfig,
                  protected: set[Path]) -> tuple[Path, ...]:
    source, error = item.source_path, item.error
    _check_sample_destination(source, directory)
    protected = protected | {source.resolve()}
    for path in _report_paths(directory, "report", formats, _DETAIL_COLUMNS):
        check_output_path(path, protected)
    row = _error_summary(source, error)
    document = {"schema_version": SCHEMA_VERSION} | _identity(source) | {
        "status": "FAIL", "error": _plain(error), "analysis_config": _plain(config),
    }
    tables = {"summary": [row]} | {key: [] for key in _DETAIL_COLUMNS}
    tables["config"] = _config_rows(config)
    with _staged_report(directory) as stage:
        step = "report"
        try:
            reports = _write_report(stage, "report", formats, document, tables)
            step = "publication"
            return publish_output_group(stage, directory, reports, protected)
        except Exception as error:
            raise _SampleExportError(step, error) from error


@dataclass(frozen=True, slots=True)
class BatchExportResult:
    output_directory: Path
    file_count: int
    error_count: int
    failed_count: int
    artifacts: tuple[Path, ...]


def _next_sample_number(directory: Path) -> int:
    if not directory.exists():
        return 1
    used = (int(path.name) for path in directory.iterdir() if path.name.isascii() and path.name.isdecimal())
    return max(used, default=0) + 1


def _export_batch_items(directory: Path, items: Iterable[BatchItem], config: AESWConfig,
                        root: Path, formats: tuple[ExportFormat, ...], protected: set[Path]) -> BatchExportResult:
    if directory.resolve() == root.resolve():
        raise ValueError("the batch output directory must differ from the input directory")
    for path in (*_report_paths(root, "summary", formats, ("errors", "config")), root / "errors.jsonl"):
        check_output_path(path, protected)
    sample_root = root / "samples"
    if sample_root.is_symlink():
        raise ValueError(f"sample report directory is a symbolic link: {sample_root}")
    if sample_root.exists() and not sample_root.is_dir():
        raise ValueError(f"sample report destination is not a directory: {sample_root}")
    summaries = []
    errors = []
    artifacts = []
    index = _next_sample_number(sample_root)
    for item in items:
        # 数字目录把样品身份留在汇总表中，避免文件名碰撞及系统路径长度问题。
        row = _error_summary(item.source_path, item.error) if item.error else _result_summary(item.result, item.source_path)
        created = False
        try:
            while True:
                sample_directory = sample_root / f"{index:04d}"
                index += 1
                try:
                    sample_directory.mkdir(parents=True, exist_ok=False)
                except FileExistsError:
                    continue
                created = True
                break
            files = (_export_error(item, sample_directory, formats, config, protected) if item.error
                     else export_esw_result(item.result, sample_directory, formats, protected_paths=protected))
        except Exception as error:
            original = error.original if isinstance(error, _SampleExportError) else error
            if created and not isinstance(original, PublicationRecoveryError):
                try:
                    shutil.rmtree(sample_directory)
                except OSError as cleanup_error:
                    _LOGGER.warning("Could not remove incomplete sample %s: %s", sample_directory, cleanup_error)
            _LOGGER.warning("%s [EXPORT_ERROR] %s", item.source_path, error)
            step = error.stage if isinstance(error, _SampleExportError) else "report" if created else "destination"
            row.update(status="FAIL", error_code="EXPORT_ERROR", export_stage=step,
                       error_type=type(original).__name__, error_message=str(error))
        else:
            artifacts.extend(files)
            row["report_directory"] = sample_directory.relative_to(root).as_posix()
            row["figures"] = [path.relative_to(root).as_posix() for path in files if path.parent == sample_directory / "figures"]
        if row["status"] == Status.FAIL:
            errors.append(row)
        summaries.append(row)

    error_count = sum(row.get("error_code") is not None for row in summaries)
    tables = {"summary": summaries, "errors": errors, "config": _config_rows(config)}
    document = {"schema_version": SCHEMA_VERSION, "directory": directory, "file_count": len(summaries),
                "error_count": error_count, "failed_count": len(errors), "analysis_config": config, "samples": summaries}
    with _staged_report(root) as stage:
        reports = _write_report(stage, "summary", formats, document, tables)
        log = stage / "errors.jsonl"
        with log.open("w", encoding="utf-8", newline="\n") as stream:
            for error in errors:
                stream.write(json.dumps(_plain(error), ensure_ascii=False, allow_nan=False) + "\n")
        artifacts.extend(publish_output_group(stage, root, (*reports, log), protected))
    return BatchExportResult(root, len(summaries), error_count, len(errors), tuple(artifacts))


def export_esw_batch(batch: BatchResult, output_directory: str | Path,
                     formats: Iterable[str | ExportFormat] = tuple(ExportFormat)) -> BatchExportResult:
    """Write an ordered batch index plus one report per file, including file errors."""
    protected = {item.source_path.resolve() for item in batch.items}
    return _export_batch_items(batch.directory, batch.items, batch.analysis_config, Path(output_directory), _formats(formats), protected)


def run_esw_batch(directory: str | Path, config: AESWConfig, output_directory: str | Path,
                  formats: Iterable[str | ExportFormat] = tuple(ExportFormat), *,
                  protected_paths: Iterable[Path] = ()) -> BatchExportResult:
    """Analyze and export one file at a time, retaining only summaries across the batch."""
    if not isinstance(config, AESWConfig):
        raise TypeError("config must be AESWConfig")
    source, target = Path(directory).absolute(), Path(output_directory)
    selected = _formats(formats)
    if source.resolve() == target.resolve():
        raise ValueError("the batch output directory must differ from the input directory")
    paths = _batch_paths(source)
    protected = {path.resolve() for path in (*paths, *protected_paths)}
    return _export_batch_items(source, _analyze_items(paths, config), config, target, selected, protected)

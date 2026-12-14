"""Batch export of HTS formulation results to CSV, JSON, Parquet, and XLSX.

Parquet requires `pyarrow`, which is an optional dependency. When it is not
installed, the export raises a clear error rather than silently degrading.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import json
from .models import HtsFormulationResult, PipelineStatus


@dataclass(frozen=True, slots=True)
class ExportResult:
    """What an export wrote."""

    path: Path
    format: str
    row_count: int
    errors: tuple[str, ...] = ()


def _row(result: HtsFormulationResult) -> dict:
    """Flatten one formulation result into a single export row."""
    return {
        "formulation_id": result.formulation_id,
        "pipeline_status": result.pipeline_status.value,
        "calibration_mode": result.calibration_mode.value,
        "calibration_state": result.calibration_state.value,
        "aesw_status": result.aesw_status.value if result.aesw_status else None,
        "aesw_confidence": result.aesw_confidence,
        "fc_status": result.fc_status.value if result.fc_status else None,
        "fc_confidence": result.fc_confidence,
        "fc_evidence_level": result.fc_evidence_level,
        "reference_electrode": result.reference_electrode,
        "e_li_vs_fc_v": result.e_li_vs_fc_v,
        "first_reduction_raw_v": result.first_window.raw.reduction.potential_v if result.first_window and result.first_window.raw.reduction else None,
        "first_reduction_vs_fc_v": result.formal_value("reduction", sustained=False),
        "first_reduction_vs_fc_provisional_v": result.provisional_value("reduction", sustained=False),
        "first_oxidation_raw_v": result.first_window.raw.oxidation.potential_v if result.first_window and result.first_window.raw.oxidation else None,
        "first_oxidation_vs_fc_v": result.formal_value("oxidation", sustained=False),
        "first_oxidation_vs_fc_provisional_v": result.provisional_value("oxidation", sustained=False),
        "sustained_reduction_raw_v": result.sustained_window.raw.reduction.potential_v if result.sustained_window and result.sustained_window.raw.reduction else None,
        "sustained_reduction_vs_fc_v": result.formal_value("reduction", sustained=True),
        "sustained_reduction_vs_fc_provisional_v": result.provisional_value("reduction", sustained=True),
        "sustained_oxidation_raw_v": result.sustained_window.raw.oxidation.potential_v if result.sustained_window and result.sustained_window.raw.oxidation else None,
        "sustained_oxidation_vs_fc_v": result.formal_value("oxidation", sustained=True),
        "sustained_oxidation_vs_fc_provisional_v": result.provisional_value("oxidation", sustained=True),
        "sigma_cal_v": result.first_window.reduction_vs_fc.sigma_v if result.first_window and result.first_window.reduction_vs_fc else None,
        "uncertainty_status": result.first_window.reduction_vs_fc.uncertainty_status.value if result.first_window and result.first_window.reduction_vs_fc else None,
        "window_width_vs_fc_v": result.first_window.width_vs_fc_v if result.first_window else None,
        "window_width_vs_fc_provisional_v": result.first_window.width_vs_fc_provisional_v if result.first_window else None,
        "review_reasons": "; ".join(result.review_reasons),
        "warnings": "; ".join(result.warnings),
        "actions": "; ".join(f"{a.action}:{a.reason}" for a in result.actions),
        "is_human_reviewed": result.is_human_reviewed,
    }


def export_batch(results: tuple[HtsFormulationResult, ...], path: Path, fmt: str = "csv") -> ExportResult:
    """Export formulation results to the requested format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = fmt.lower()
    rows = [_row(result) for result in results]

    if fmt == "csv":
        return _export_csv(rows, path)
    if fmt == "json":
        return _export_json(rows, path)
    if fmt == "parquet":
        return _export_parquet(rows, path)
    if fmt == "xlsx":
        return _export_xlsx(rows, path)
    raise ValueError(f"unsupported export format {fmt!r}")


def _export_csv(rows: list[dict], path: Path) -> ExportResult:
    if not rows:
        path.write_text("", encoding="utf-8")
        return ExportResult(path, "csv", 0)
    keys = list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return ExportResult(path, "csv", len(rows))


def _export_json(rows: list[dict], path: Path) -> ExportResult:
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return ExportResult(path, "json", len(rows))


def _export_parquet(rows: list[dict], path: Path) -> ExportResult:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError(
            "Parquet export requires pyarrow. Install it with: uv add pyarrow"
        ) from error
    if not rows:
        path.write_text("", encoding="utf-8")
        return ExportResult(path, "parquet", 0)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)
    return ExportResult(path, "parquet", len(rows))


def _export_xlsx(rows: list[dict], path: Path) -> ExportResult:
    try:
        from openpyxl import Workbook
    except ImportError as error:
        raise RuntimeError(
            "XLSX export requires openpyxl. Install it with: uv add openpyxl"
        ) from error
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "HTS Results"
    if rows:
        keys = list(rows[0])
        sheet.append(keys)
        for row in rows:
            sheet.append([row.get(k) for k in keys])
    workbook.save(path)
    workbook.close()
    return ExportResult(path, "xlsx", len(rows))


def export_modeling_ready(
    results: tuple[HtsFormulationResult, ...],
    path: Path,
    fmt: str = "csv",
) -> ExportResult:
    """Export only READY_FOR_MODELING and human-reviewed-approved results.

    This subset is safe for downstream ML/BO pipelines: every row has a formal
    calibrated window and a passed quality gate.
    """
    eligible = tuple(
        result for result in results
        if result.pipeline_status is PipelineStatus.READY_FOR_MODELING
        or (result.is_human_reviewed and result.diagnostics.get("review", {}).get("decision") == "APPROVE_AS_IS")
    )
    return export_batch(eligible, path, fmt)


def export_recommended_actions(
    results: tuple[HtsFormulationResult, ...],
    path: Path,
) -> Path:
    """Write all aggregated next-experiment suggestions to JSON."""
    payload = [action.as_dict() for result in results for action in result.actions]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path

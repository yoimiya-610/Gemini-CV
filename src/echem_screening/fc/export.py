"""Strict JSON reports and configuration dumps for Fc/Fc⁺ analysis.

The report is the audit trail. It carries every candidate pair with the exact
per-component evidence that produced its score, because a verdict that cannot
be retraced is not usable for a formulation decision.

The confidence score is a rule-based evidence score in `[0, 1]`. It is not a
probability, and the report says so next to the number.
"""

from __future__ import annotations

import json
from dataclasses import fields, is_dataclass
from enum import StrEnum
from math import isfinite
from pathlib import Path

import numpy as np

from ..io import InputReport
from ..io._paths import atomic_output_path, check_output_path
from .config import FcConfig
from .models import (
    CandidateScore, DifferenceResult, FcResult, PeakPair, QCFlag, ScoreBreakdown,
)

SCHEMA_VERSION = "1.0"
SCORE_BASIS = (
    "Rule-based evidence score in [0, 1] built from six weighted components with a "
    "level-dependent cap. It is not a statistical probability and must not be reported as one."
)


def _plain(value):
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, np.ndarray):
        raise ValueError("raw signal arrays are not report fields; summarise them instead")
    if isinstance(value, float):
        return value if isfinite(value) else None
    if is_dataclass(value):
        return {item.name: _plain(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, dict):
        return {str(_plain(key)): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _flag(flag: QCFlag) -> dict:
    return {"code": flag.code, "severity": flag.severity.value, "message": flag.message,
            "value": _plain(flag.value), "unit": flag.unit}


def _breakdown(breakdown: ScoreBreakdown | None) -> dict | None:
    if breakdown is None:
        return None
    return {
        "score": breakdown.score,
        "raw_score": breakdown.raw_score,
        "level_cap": breakdown.level_cap,
        "level": int(breakdown.level),
        "level_name": breakdown.level.name,
        "factor": breakdown.factor,
        "deductions": list(breakdown.deductions),
        "items": [
            {"name": item.name, "weight": item.weight, "state": item.state.value,
             "score": item.score, "contribution": None if item.score is None else item.score * item.weight,
             "reason": item.reason}
            for item in breakdown.items
        ],
    }


def _pair(pair: PeakPair) -> dict:
    return {
        "pair_id": pair.pair_id,
        "evidence_level": int(pair.evidence_level),
        "anodic": {
            "potential_v": pair.anodic.potential_v,
            "raw_potential_v": pair.anodic.raw_potential_v,
            "discrete_potential_v": pair.anodic.discrete_potential_v,
            "current": pair.anodic.corrected_current,
            "current_a": pair.anodic.corrected_current_a,
            "signal_unit": pair.anodic.signal_unit,
            "prominence": pair.anodic.prominence,
            "half_width_v": pair.anodic.half_width_v,
            "snr": pair.anodic.snr,
            "symmetry": pair.anodic.symmetry,
            "overlap": pair.anodic.overlap,
            "vertex_r_squared": pair.anodic.vertex.r_squared,
            "vertex_reason": pair.anodic.vertex.reason,
        },
        "cathodic": {
            "potential_v": pair.cathodic.potential_v,
            "raw_potential_v": pair.cathodic.raw_potential_v,
            "discrete_potential_v": pair.cathodic.discrete_potential_v,
            "current": pair.cathodic.corrected_current,
            "current_a": pair.cathodic.corrected_current_a,
            "signal_unit": pair.cathodic.signal_unit,
            "prominence": pair.cathodic.prominence,
            "half_width_v": pair.cathodic.half_width_v,
            "snr": pair.cathodic.snr,
            "symmetry": pair.cathodic.symmetry,
            "overlap": pair.cathodic.overlap,
            "vertex_r_squared": pair.cathodic.vertex.r_squared,
            "vertex_reason": pair.cathodic.vertex.reason,
        },
        "delta_ep_raw_v": pair.delta_ep_raw_v,
        "delta_ep_corr_v": pair.delta_ep_corr_v,
        "delta_ep_v": pair.delta_ep_v,
        "theoretical_delta_ep_v": pair.theoretical_delta_ep_v,
        "theoretical_half_width_v": pair.theoretical_half_width_v,
        "midpoint_raw_v": pair.midpoint_raw_v,
        "midpoint_corrected_v": pair.midpoint_corrected_v,
        "midpoint_candidate_v": pair.midpoint_candidate_v,
        "current_ratio": pair.current_ratio,
        "ir_shift_v": pair.ir_shift_v,
        "flags": [_flag(flag) for flag in pair.flags],
    }


def _candidate(candidate: CandidateScore) -> dict:
    return {"rank": candidate.rank, "score": candidate.score, **_pair(candidate.pair),
            "score_breakdown": _breakdown(candidate.breakdown)}


def _difference_summary(result: DifferenceResult | None) -> dict | None:
    """Describe the difference without dumping the raw arrays."""
    if result is None:
        return None

    def side(values, potentials) -> dict | None:
        if values is None or potentials is None or values.size == 0:
            return None
        return {
            "n_points": int(values.size),
            "amplitude": float(np.ptp(values)),
            "maximum": float(np.max(values)),
            "minimum": float(np.min(values)),
            "potential_at_maximum_v": float(potentials[int(np.argmax(values))]),
        }

    return {
        "oxidation": side(result.oxidation, result.potential_oxidation_v),
        "reduction": side(result.reduction, result.potential_reduction_v),
        "reference_shift_v": result.reference_shift_v,
        "comparable_width_v": result.comparable_width_v,
        "flags": [_flag(flag) for flag in result.flags],
    }


def _inputs(reports: tuple[InputReport, ...]) -> list[dict]:
    payload = []
    for report in reports:
        payload.append({
            "source_path": str(report.source_path),
            "file_format": report.file_format,
            "columns": report.columns,
            "source_units": report.source_units,
            "input_rows": report.input_rows,
            "rows_retained": report.rows_retained,
            "dropped_row_count": len(report.dropped_source_rows),
            "delimiter": report.delimiter,
            "encoding": report.encoding,
            "sheet": report.sheet,
            "warnings": list(report.warnings),
        })
    return payload


def report_payload(result: FcResult, inputs: tuple[InputReport, ...] = ()) -> dict:
    """Build the complete, JSON-safe report for one formulation."""
    action = None if result.recommended_action is None else result.recommended_action.as_dict()
    return {
        "schema_version": SCHEMA_VERSION,
        "module": "fc",
        "formulation_id": result.formulation_id,
        "sample_id": result.sample_id,
        "status": result.status.value,
        "evidence_level": int(result.evidence_level),
        "evidence_level_name": result.evidence_level.name,
        "confidence_score": result.confidence_score,
        "confidence_basis": SCORE_BASIS,
        "reference_electrode": result.reference_electrode,
        "midpoint": {
            "e_pa_raw_v": result.e_pa_raw_v,
            "e_pc_raw_v": result.e_pc_raw_v,
            "e_pa_corr_v": result.e_pa_corr_v,
            "e_pc_corr_v": result.e_pc_corr_v,
            "e_pa_v": result.e_pa_v,
            "e_pc_v": result.e_pc_v,
            "e_mid_candidate_v": result.e_mid_candidate_v,
            "e_half_v": result.e_half_v,
            "e_half_released": result.e_half_v is not None,
            "delta_ep_v": result.delta_ep_v,
            "delta_ep_raw_v": result.delta_ep_raw_v,
            "delta_ep_corr_v": result.delta_ep_corr_v,
            "current_ratio": result.current_ratio,
            "i_pa": result.i_pa,
            "i_pc": result.i_pc,
            "peak_half_width_v": _plain(result.peak_half_width_v),
            "half_potential_offset_v": _plain(result.half_potential_offset_v),
            "e_li_vs_fc_v": result.e_li_vs_fc_v,
            "li_referenced_calibration_uncertainty_v": result.li_referenced_calibration_uncertainty_v,
        },
        "score_breakdown": _breakdown(result.score_breakdown),
        "candidates": [_candidate(item) for item in result.candidate_scores],
        "native_peaks": [
            {
                "peak_id": peak.peak_id, "direction": peak.direction.value, "cycle": peak.cycle,
                "potential_v": peak.potential_v, "raw_potential_v": peak.raw_potential_v,
                "current": peak.corrected_current, "prominence": peak.prominence,
                "half_width_v": peak.half_width_v, "snr": peak.snr, "overlap": peak.overlap,
                "flags": [_flag(flag) for flag in peak.qc_flags],
            }
            for peak in result.native_peaks
        ],
        "concentration": {
            "fits": [_plain(item) for item in result.concentration_fit_results],
            "pointwise": None if result.pointwise_response is None else {
                "state": result.pointwise_response.state.value,
                "reason": result.pointwise_response.reason,
                "peak_potentials_v": list(result.pointwise_response.peak_potentials_v),
                "n_points": int(result.pointwise_response.potential_v.size),
            },
        },
        "scan_rate": [_plain(item) for item in result.scan_rate_fit_results],
        "blank": {
            "comparison": _plain(result.blank_comparison),
            "difference": _difference_summary(result.difference),
        },
        "uncertainty": _plain(result.uncertainty),
        "warnings": list(result.warnings),
        "flags": [_flag(flag) for flag in result.flags],
        "recommended_action": action,
        "diagnostics": _plain(result.diagnostics),
        "reference_calibration": _plain(result.reference_calibration),
        "config": config_dict(result.analysis_config),
        "inputs": _inputs(inputs),
    }


def config_dict(config: FcConfig) -> dict:
    """Serialise a validated configuration as plain YAML/JSON data."""
    return _plain(config)


def report_text(result: FcResult, inputs: tuple[InputReport, ...] = ()) -> str:
    return json.dumps(report_payload(result, inputs), indent=2, sort_keys=False, allow_nan=False)


def write_fc_report(
    result: FcResult, path: str | Path, *, protected: set[Path] | None = None,
    inputs: tuple[InputReport, ...] = (),
) -> Path:
    """Write the report atomically, refusing to overwrite an input or config file."""
    destination = Path(path)
    check_output_path(destination, set() if protected is None else protected)
    with atomic_output_path(destination) as temporary:
        temporary.write_text(report_text(result, inputs) + "\n", encoding="utf-8")
    return destination


_YAML_RESERVED = frozenset({
    "null", "~", "true", "false", "yes", "no", "on", "off", ".nan", ".inf", "-.inf",
})
_UNSAFE_CHARACTERS = frozenset(":{}[],#&*!|>'\"%@`")


def _float_text(value: float) -> str:
    """Render a float so PyYAML reads it back as a float, not a string.

    YAML only resolves a float when the mantissa contains a decimal point, so
    `1e-12` would be read back as text and fail the typed configuration check.
    """
    text = repr(float(value))
    mantissa, _, exponent = text.lower().partition("e")
    if "." not in mantissa:
        mantissa += ".0"
    return mantissa if not exponent else f"{mantissa}e{exponent.lstrip('+')}"


def _scalar_text(value) -> str | None:
    """Render a scalar inline, or return None when the value needs its own block."""
    if isinstance(value, StrEnum):
        value = value.value
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return _float_text(value)
    if isinstance(value, str):
        reserved = value.lower() in _YAML_RESERVED
        readable = value[:1].isalnum() and value.strip() == value and not (_UNSAFE_CHARACTERS & set(value))
        return value if readable and not reserved else json.dumps(value)
    return None


def _render_block(value, indent: int) -> str:
    pad = " " * indent
    inline = _scalar_text(value)
    if inline is not None:
        return f"{pad}{inline}\n"
    if is_dataclass(value):
        lines = []
        for item in fields(value):
            child = getattr(value, item.name)
            rendered = _scalar_text(child)
            if rendered is None and isinstance(child, (tuple, list)) and not child:
                rendered = "[]"
            if rendered is None:
                lines.append(f"{pad}{item.name}:\n{_render_block(child, indent + 2)}")
            else:
                lines.append(f"{pad}{item.name}: {rendered}\n")
        return "".join(lines)
    if isinstance(value, (tuple, list)):
        return "".join(f"{pad}- {_render_block(item, indent + 2).strip()}\n" for item in value)
    raise TypeError(f"cannot render {type(value).__name__} as configuration YAML")


def default_config_yaml() -> str:
    """Render the complete default configuration as a commented YAML document."""
    header = (
        "# Default Fc/Fc⁺ analysis configuration.\n"
        "#\n"
        "# Thresholds are engineering starting values, not calibrated constants.\n"
        "# Revise them from measured evidence and record the change.\n"
        "# Potentials are volts on the reference scale reported by the instrument.\n"
        "# Currents are in the configured signal unit (mA/cm² by default).\n"
    )
    return header + _render_block(FcConfig(), 0).rstrip("\n") + "\n"

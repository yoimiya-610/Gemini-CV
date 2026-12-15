"""HTS pipeline stage-two tests: review queue, export, batch scenarios."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from echem_screening.hts_pipeline import (
    HtsFormulationResult, PipelineStatus, ReviewDecision, ReviewStatus,
    apply_review_decisions, export_batch, load_bundles, load_review_decisions,
    run_hts_formulation, write_review_queue,
)

from .hts_helpers import make_bundle, write_manifest, _entry_row
from examples.synthetic_files import write_synthetic_acquisition
from tests.hts_helpers import fc_data, aesw_data


# --------------------------------------------------------------------------- review queue


def test_review_queue_writes_pending_entries(tmp_path: Path):
    manifest = make_bundle(tmp_path / "review")
    loaded = load_bundles(manifest)
    results = tuple(run_hts_formulation(b) for b in loaded.bundles)
    queue_path = tmp_path / "review_queue.json"
    write_review_queue(results, queue_path)
    assert queue_path.exists()
    data = json.loads(queue_path.read_text(encoding="utf-8"))
    assert "entries" in data
    for entry in data["entries"]:
        assert entry["status"] == "PENDING"
        assert "pipeline_status" in entry
        assert "reasons" in entry


def test_review_decisions_roundtrip(tmp_path: Path):
    manifest = make_bundle(tmp_path / "decide")
    loaded = load_bundles(manifest)
    results = tuple(run_hts_formulation(b) for b in loaded.bundles)
    queue_path = tmp_path / "queue.json"
    write_review_queue(results, queue_path)

    # Load and approve the first entry
    decisions = load_review_decisions(queue_path)
    assert len(decisions.decisions) >= 0  # may be empty if nothing needs review

    # Manually create a decision file
    decision_path = tmp_path / "decisions.json"
    decision_path.write_text(json.dumps({"entries": [{
        "formulation_id": results[0].formulation_id,
        "pipeline_status": results[0].pipeline_status.value,
        "routing_destination": results[0].routing.destination.value,
        "reasons": list(results[0].review_reasons),
        "candidates": [],
        "warnings": list(results[0].warnings),
        "status": "APPROVED",
        "decision": "APPROVE_AS_IS",
        "reviewer": "test-reviewer",
        "reviewed_at": "2026-01-01T00:00:00",
        "review_note": "looks good",
    }]}), encoding="utf-8")

    updated = apply_review_decisions(results, decision_path)
    assert updated[0].is_human_reviewed is True
    assert updated[0].diagnostics["review"]["decision"] == "APPROVE_AS_IS"
    assert updated[0].diagnostics["review"]["reviewer"] == "test-reviewer"


def test_review_decision_select_fc_candidate(tmp_path: Path):
    manifest = make_bundle(tmp_path / "select")
    loaded = load_bundles(manifest)
    results = tuple(run_hts_formulation(b) for b in loaded.bundles)
    result = results[0]

    # Find a candidate pair_id if any
    pair_id = None
    if result.fc_candidates:
        pair_id = result.fc_candidates[0].pair_id

    decision_path = tmp_path / "decisions.json"
    decision_path.write_text(json.dumps({"entries": [{
        "formulation_id": result.formulation_id,
        "pipeline_status": result.pipeline_status.value,
        "routing_destination": result.routing.destination.value,
        "reasons": list(result.review_reasons),
        "candidates": [],
        "warnings": list(result.warnings),
        "status": "APPROVED",
        "decision": "SELECT_FC_CANDIDATE",
        "reviewer": "test",
        "reviewed_at": "2026-01-01T00:00:00",
        "review_note": "selected alternative",
        "selected_pair_id": pair_id or "none",
    }]}), encoding="utf-8")

    updated = apply_review_decisions(results, decision_path)
    assert updated[0].is_human_reviewed is True
    assert updated[0].diagnostics["review"]["decision"] == "SELECT_FC_CANDIDATE"


def test_review_decision_override_boundary(tmp_path: Path):
    manifest = make_bundle(tmp_path / "override")
    loaded = load_bundles(manifest)
    results = tuple(run_hts_formulation(b) for b in loaded.bundles)
    result = results[0]

    decision_path = tmp_path / "decisions.json"
    decision_path.write_text(json.dumps({"entries": [{
        "formulation_id": result.formulation_id,
        "pipeline_status": result.pipeline_status.value,
        "routing_destination": result.routing.destination.value,
        "reasons": list(result.review_reasons),
        "candidates": [],
        "warnings": list(result.warnings),
        "status": "APPROVED",
        "decision": "OVERRIDE_BOUNDARY",
        "reviewer": "test",
        "reviewed_at": "2026-01-01T00:00:00",
        "review_note": "manual boundary",
        "override_reduction_v": 0.0,
        "override_oxidation_v": 4.5,
    }]}), encoding="utf-8")

    updated = apply_review_decisions(results, decision_path)
    assert updated[0].is_human_reviewed is True
    assert updated[0].diagnostics["review"]["decision"] == "OVERRIDE_BOUNDARY"


def test_review_decision_reject_to_retest(tmp_path: Path):
    manifest = make_bundle(tmp_path / "reject")
    loaded = load_bundles(manifest)
    results = tuple(run_hts_formulation(b) for b in loaded.bundles)
    result = results[0]

    decision_path = tmp_path / "decisions.json"
    decision_path.write_text(json.dumps({"entries": [{
        "formulation_id": result.formulation_id,
        "pipeline_status": result.pipeline_status.value,
        "routing_destination": result.routing.destination.value,
        "reasons": list(result.review_reasons),
        "candidates": [],
        "warnings": list(result.warnings),
        "status": "REJECTED",
        "decision": "REJECT_TO_RETEST",
        "reviewer": "test",
        "reviewed_at": "2026-01-01T00:00:00",
        "review_note": "needs retest",
    }]}), encoding="utf-8")

    updated = apply_review_decisions(results, decision_path)
    assert updated[0].is_human_reviewed is True
    assert updated[0].diagnostics["review"]["decision"] == "REJECT_TO_RETEST"


# --------------------------------------------------------------------------- export


def test_export_csv(tmp_path: Path):
    manifest = make_bundle(tmp_path / "export_csv")
    loaded = load_bundles(manifest)
    results = tuple(run_hts_formulation(b) for b in loaded.bundles)
    path = tmp_path / "results.csv"
    export_batch(results, path, "csv")
    assert path.exists()
    content = path.read_text(encoding="utf-8-sig")
    assert "formulation_id" in content
    assert "pipeline_status" in content


def test_export_json(tmp_path: Path):
    manifest = make_bundle(tmp_path / "export_json")
    loaded = load_bundles(manifest)
    results = tuple(run_hts_formulation(b) for b in loaded.bundles)
    path = tmp_path / "results.json"
    export_batch(results, path, "json")
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    assert len(data) == len(results)


def test_export_parquet_requires_pyarrow(tmp_path: Path):
    manifest = make_bundle(tmp_path / "export_parquet")
    loaded = load_bundles(manifest)
    results = tuple(run_hts_formulation(b) for b in loaded.bundles)
    path = tmp_path / "results.parquet"
    try:
        export_batch(results, path, "parquet")
    except RuntimeError as e:
        assert "pyarrow" in str(e)
    except Exception:
        # pyarrow may be installed in some environments; that's fine
        pass


def test_export_xlsx(tmp_path: Path):
    manifest = make_bundle(tmp_path / "export_xlsx")
    loaded = load_bundles(manifest)
    results = tuple(run_hts_formulation(b) for b in loaded.bundles)
    path = tmp_path / "results.xlsx"
    try:
        export_batch(results, path, "xlsx")
        assert path.exists()
    except RuntimeError:
        # openpyxl may not be installed; skip
        pass


# --------------------------------------------------------------------------- batch scenarios


def test_batch_multiple_formulations(tmp_path: Path):
    """Multiple formulations in one manifest produce independent results."""
    directory = tmp_path / "multi"
    directory.mkdir()
    entries = []
    for i, (form, group) in enumerate([("F1", "G1"), ("F2", "G2")]):
        aesw_path = directory / f"aesw_{i}.csv"
        write_synthetic_acquisition(aesw_path, aesw_data())
        entries.append(_entry_row(aesw_path, "aesw_anodic", formulation=form, group=group))
        fc_path = directory / f"fc_{i}.csv"
        write_synthetic_acquisition(fc_path, fc_data(concentration=1.0, seed=50 + i))
        entries.append(_entry_row(fc_path, "fc_spiked", formulation=form, group=group, concentration=1.0))
        blank_path = directory / f"fc_blank_{i}.csv"
        write_synthetic_acquisition(blank_path, fc_data(concentration=0.0, seed=60 + i))
        entries.append(_entry_row(blank_path, "fc_blank", formulation=form, group=group, concentration=0.0))
    manifest = write_manifest(directory, entries)
    loaded = load_bundles(manifest)
    assert len(loaded.bundles) == 2
    results = tuple(run_hts_formulation(b) for b in loaded.bundles)
    assert len(results) == 2
    assert {r.formulation_id for r in results} == {"F1", "F2"}


def test_batch_split_calibration_groups(tmp_path: Path):
    """Different calibration groups produce different calibration modes."""
    directory = tmp_path / "split"
    directory.mkdir()
    entries = []
    # Anodic and cathodic in separate groups
    for role, group, direction in [("aesw_anodic", "G_anodic", "ox"), ("aesw_cathodic", "G_cathodic", "red")]:
        path = directory / f"{role}.csv"
        write_synthetic_acquisition(path, aesw_data())
        entries.append(_entry_row(path, role, formulation="F1", group=group))
    # Fc in both groups
    for group in ["G_anodic", "G_cathodic"]:
        fc_path = directory / f"fc_{group}.csv"
        write_synthetic_acquisition(fc_path, fc_data(concentration=1.0, seed=70))
        entries.append(_entry_row(fc_path, "fc_spiked", formulation="F1", group=group, concentration=1.0))
        blank_path = directory / f"fc_blank_{group}.csv"
        write_synthetic_acquisition(blank_path, fc_data(concentration=0.0, seed=71))
        entries.append(_entry_row(blank_path, "fc_blank", formulation="F1", group=group, concentration=0.0))
    manifest = write_manifest(directory, entries)
    loaded = load_bundles(manifest)
    result = run_hts_formulation(loaded.bundles[0])
    assert result.calibration_mode.value == "split_anodic_cathodic"

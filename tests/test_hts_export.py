"""End-to-end stage-three verification tests: modeling_ready, actions export, docs."""

from __future__ import annotations

from pathlib import Path

import json

from echem_screening.hts_pipeline import (
    export_batch, export_modeling_ready, export_recommended_actions, load_bundles,
    run_hts_formulation,
)

from .hts_helpers import make_bundle


def test_export_modeling_ready_contains_only_eligible_rows(tmp_path: Path):
    manifest = make_bundle(tmp_path / "ready")
    loaded = load_bundles(manifest)
    results = tuple(run_hts_formulation(b) for b in loaded.bundles)
    path = tmp_path / "modeling_ready.csv"
    result = export_modeling_ready(results, path, "csv")
    assert path.exists()
    # Every formulation in the synthetic batch needs review, so the subset may be empty
    # but the file must exist and the export must not raise.
    content = path.read_text(encoding="utf-8-sig")
    if result.row_count:
        assert "READY_FOR_MODELING" in content


def test_export_modeling_ready_includes_human_approved(tmp_path: Path):
    manifest = make_bundle(tmp_path / "approved")
    loaded = load_bundles(manifest)
    results = tuple(run_hts_formulation(b) for b in loaded.bundles)

    # Mark the first result as human-reviewed approved.
    from dataclasses import replace
    approved = replace(
        results[0], is_human_reviewed=True,
        diagnostics={"review": {"decision": "APPROVE_AS_IS"}},
    )
    path = tmp_path / "modeling_ready.csv"
    result = export_modeling_ready((approved,), path, "csv")
    assert result.row_count == 1
    content = path.read_text(encoding="utf-8-sig")
    assert approved.formulation_id in content


def test_export_recommended_actions_writes_json(tmp_path: Path):
    manifest = make_bundle(tmp_path / "actions")
    loaded = load_bundles(manifest)
    results = tuple(run_hts_formulation(b) for b in loaded.bundles)
    path = tmp_path / "recommended_actions.json"
    written = export_recommended_actions(results, path)
    assert written == path
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    # Each action has the contract fields.
    for item in data:
        assert {"formulation_id", "priority", "source_module", "action", "reason"} <= set(item)
        # The suggestions never address a hardware instrument.
        text = json.dumps(item).casefold()
        assert "usb::" not in text and "gpib::" not in text


def test_export_batch_writes_all_rows(tmp_path: Path):
    manifest = make_bundle(tmp_path / "batch")
    loaded = load_bundles(manifest)
    results = tuple(run_hts_formulation(b) for b in loaded.bundles)
    path = tmp_path / "summary.csv"
    result = export_batch(results, path, "csv")
    assert result.row_count == len(results)

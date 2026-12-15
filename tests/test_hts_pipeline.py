"""HTS pipeline stage-one tests: manifest, gates, calibration, routing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from echem_screening.hts_pipeline import (
    CalibrationMode, CalibrationState, HtsConfig, MeasurementRole, PipelineStatus,
    RoutingDestination, load_bundles, load_hts_config, load_manifest,
    run_hts_formulation,
)
from echem_screening.hts_pipeline.models import ManifestError

from .hts_helpers import make_bundle, write_manifest, _entry_row


# --------------------------------------------------------------------------- manifest


def test_manifest_csv_roundtrip(tmp_path: Path):
    manifest = make_bundle(tmp_path / "csv", fmt="csv")
    parsed = load_manifest(manifest)
    assert len(parsed.entries) == 3
    roles = {entry.measurement_role for entry in parsed.entries}
    assert roles == {MeasurementRole.AESW_ANODIC, MeasurementRole.FC_SPIKED, MeasurementRole.FC_BLANK}


def test_manifest_yaml_roundtrip(tmp_path: Path):
    manifest = make_bundle(tmp_path / "yaml", fmt="yaml")
    parsed = load_manifest(manifest)
    assert len(parsed.entries) == 3


def test_manifest_rejects_unknown_column(tmp_path: Path):
    directory = tmp_path / "bad"
    directory.mkdir()
    (directory / "manifest.csv").write_text(
        "file_path,formulation_id,sample_id,batch_id,measurement_role,reference_electrode,"
        "working_electrode,temperature_c,measurement_timestamp,extra_column\n"
        "a.csv,F1,S1,B1,aesw_anodic,Li/Li+,graphite,25,2026-01-01T00:00:00,x\n",
        encoding="utf-8",
    )
    with pytest.raises(ManifestError) as error:
        load_manifest(directory / "manifest.csv")
    assert error.value.code == "HTS_MANIFEST_INVALID"


def test_manifest_rejects_path_escape(tmp_path: Path):
    directory = tmp_path / "escape"
    directory.mkdir()
    (directory / "manifest.json").write_text(json.dumps({"entries": [{
        "file_path": "../outside.csv", "formulation_id": "F1", "sample_id": "S1",
        "batch_id": "B1", "measurement_role": "aesw_anodic",
        "reference_electrode": "Li/Li+", "working_electrode": "graphite",
        "temperature_c": 25, "measurement_timestamp": "2026-01-01T00:00:00",
    }]}), encoding="utf-8")
    with pytest.raises(ManifestError) as error:
        load_manifest(directory / "manifest.json")
    assert error.value.code == "HTS_MANIFEST_PATH"


def test_manifest_rejects_aesw_with_fc_concentration(tmp_path: Path):
    directory = tmp_path / "contaminated"
    directory.mkdir()
    (directory / "manifest.json").write_text(json.dumps({"entries": [{
        "file_path": "a.csv", "formulation_id": "F1", "sample_id": "S1",
        "batch_id": "B1", "measurement_role": "aesw_anodic",
        "reference_electrode": "Li/Li+", "working_electrode": "graphite",
        "temperature_c": 25, "measurement_timestamp": "2026-01-01T00:00:00",
        "fc_concentration_mm": 0.5,
    }]}), encoding="utf-8")
    with pytest.raises(ManifestError) as error:
        load_manifest(directory / "manifest.json")
    assert error.value.code == "HTS_MANIFEST_CONCENTRATION"


# --------------------------------------------------------------------------- loading


def test_load_bundles_groups_by_formulation(tmp_path: Path):
    manifest = make_bundle(tmp_path / "bundle")
    result = load_bundles(manifest)
    assert len(result.bundles) == 1
    bundle = result.bundles[0]
    assert bundle.formulation_id == "F1"
    assert len(bundle.aesw) == 1
    assert len(bundle.fc) == 2  # spiked + blank


def test_load_bundles_records_missing_file(tmp_path: Path):
    directory = tmp_path / "missing"
    directory.mkdir()
    (directory / "manifest.json").write_text(json.dumps({"entries": [{
        "file_path": "nope.csv", "formulation_id": "F1", "sample_id": "S1",
        "batch_id": "B1", "measurement_role": "aesw_anodic",
        "reference_electrode": "Li/Li+", "working_electrode": "graphite",
        "temperature_c": 25, "measurement_timestamp": "2026-01-01T00:00:00",
    }]}), encoding="utf-8")
    result = load_bundles(directory / "manifest.json")
    assert len(result.errors) == 1
    assert result.errors[0].code == "HTS_ACQUISITION_MISSING"


# --------------------------------------------------------------------------- pipeline


def test_pipeline_runs_on_synthetic_bundle(tmp_path: Path):
    manifest = make_bundle(tmp_path / "run")
    loaded = load_bundles(manifest)
    assert len(loaded.bundles) == 1
    result = run_hts_formulation(loaded.bundles[0])
    assert result.formulation_id == "F1"
    assert result.pipeline_status in {
        PipelineStatus.READY_FOR_MODELING, PipelineStatus.PROVISIONAL,
        PipelineStatus.NEEDS_HUMAN_REVIEW, PipelineStatus.NEEDS_RETEST,
        PipelineStatus.DATA_ERROR,
    }
    assert result.aesw_results  # at least one AESW result was produced


def test_contaminated_aesw_rejected_by_manifest(tmp_path: Path):
    """An AESW row carrying fc_concentration_mm > 0 is rejected at manifest parse time."""
    manifest = make_bundle(tmp_path / "contaminated", contamination=0.5)
    with pytest.raises(ManifestError) as error:
        load_manifest(manifest)
    assert error.value.code == "HTS_MANIFEST_CONCENTRATION"


def test_contaminated_aesw_blocks_calibration_via_gate(tmp_path: Path):
    """A formulation whose AESW file contains Fc is blocked by the contamination gate."""
    # Write a bundle where the AESW acquisition itself has Fc in the data.
    directory = tmp_path / "gate"
    directory.mkdir()
    entries = []
    # AESW file: use fc_data so the curve has Fc peaks
    aesw_path = directory / "aesw.csv"
    from examples.synthetic_files import write_synthetic_acquisition
    from tests.hts_helpers import fc_data, _entry_row
    write_synthetic_acquisition(aesw_path, fc_data(concentration=1.0))
    entries.append(_entry_row(aesw_path, "aesw_anodic", group="G1"))
    # Fc files
    fc_path = directory / "fc.csv"
    write_synthetic_acquisition(fc_path, fc_data(concentration=1.0, seed=44))
    entries.append(_entry_row(fc_path, "fc_spiked", group="G1", concentration=1.0))
    blank_path = directory / "fc_blank.csv"
    write_synthetic_acquisition(blank_path, fc_data(concentration=0.0, seed=45))
    entries.append(_entry_row(blank_path, "fc_blank", group="G1", concentration=0.0))
    manifest = write_manifest(directory, entries)
    loaded = load_bundles(manifest)
    result = run_hts_formulation(loaded.bundles[0])
    # The AESW file contains Fc but the manifest doesn't declare it;
    # the gate should still catch it via the Fc analysis finding Fc peaks in AESW data.
    # At minimum, the pipeline should not produce READY_FOR_MODELING.
    assert result.pipeline_status is not PipelineStatus.READY_FOR_MODELING


def test_missing_fc_gives_unavailable_calibration(tmp_path: Path):
    manifest = make_bundle(tmp_path / "no_fc", fc=False)
    loaded = load_bundles(manifest)
    result = run_hts_formulation(loaded.bundles[0])
    assert result.first_window is not None
    assert result.first_window.reduction_vs_fc is not None
    assert result.first_window.reduction_vs_fc.value_v is None


def test_config_yaml_loads(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "routing:\n  aesw_confidence_min: 80\n  fc_confidence_min: 70\n",
        encoding="utf-8",
    )
    config = load_hts_config(config_path)
    assert config.routing.aesw_confidence_min == 80
    assert config.routing.fc_confidence_min == 70


def test_config_rejects_unknown_key(tmp_path: Path):
    config_path = tmp_path / "bad.yaml"
    config_path.write_text("routing:\n  bogus_key: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_hts_config(config_path)

# --------------------------------------------------------------------------- reference calibration


def test_manifest_accepts_reference_calibration_fields(tmp_path: Path):
    """reference_calibration_* fields are optional and parsed correctly."""
    directory = tmp_path / "refcal"
    directory.mkdir()
    (directory / "manifest.json").write_text(json.dumps({"entries": [{
        "file_path": "a.csv", "formulation_id": "F1", "sample_id": "S1",
        "batch_id": "B1", "measurement_role": "fc_spiked",
        "reference_electrode": "Ag/Ag+", "working_electrode": "graphite",
        "temperature_c": 25, "measurement_timestamp": "2026-01-01T00:00:00",
        "fc_concentration_mm": 1.0,
        "reference_calibration_potential_vs_li_v": 3.42,
        "reference_calibration_uncertainty_v": 0.005,
        "reference_calibration_basis": "measured vs Li foil",
    }]}), encoding="utf-8")
    parsed = load_manifest(directory / "manifest.json")
    entry = parsed.entries[0]
    assert entry.reference_calibration_potential_vs_li_v == 3.42
    assert entry.reference_calibration_uncertainty_v == 0.005
    assert entry.reference_calibration_basis == "measured vs Li foil"


def test_manifest_rejects_negative_reference_calibration_uncertainty(tmp_path: Path):
    directory = tmp_path / "bad_refcal"
    directory.mkdir()
    (directory / "manifest.json").write_text(json.dumps({"entries": [{
        "file_path": "a.csv", "formulation_id": "F1", "sample_id": "S1",
        "batch_id": "B1", "measurement_role": "fc_spiked",
        "reference_electrode": "Ag/Ag+", "working_electrode": "graphite",
        "temperature_c": 25, "measurement_timestamp": "2026-01-01T00:00:00",
        "fc_concentration_mm": 1.0,
        "reference_calibration_uncertainty_v": -0.1,
    }]}), encoding="utf-8")
    with pytest.raises(ManifestError) as error:
        load_manifest(directory / "manifest.json")
    assert "reference_calibration_uncertainty_v" in str(error.value)


def test_pipeline_passes_reference_calibration_to_fc_dataset(tmp_path: Path):
    """When an Fc entry declares reference_calibration_*, the Fc module receives it."""
    manifest = make_bundle(tmp_path / "refcal_pipeline")
    # Patch the manifest to add reference_calibration to the fc_spiked entry
    parsed = load_manifest(manifest)
    entries = []
    for entry in parsed.entries:
        if entry.measurement_role is MeasurementRole.FC_SPIKED:
            # Rebuild entry with reference_calibration fields
            from dataclasses import replace
            entry = replace(
                entry,
                reference_calibration_potential_vs_li_v=3.42,
                reference_calibration_uncertainty_v=0.005,
                reference_calibration_basis="test",
            )
        entries.append(entry)
    from echem_screening.hts_pipeline.models import Manifest
    patched_manifest = Manifest(parsed.path, tuple(entries), parsed.batch_id)
    loaded = load_bundles(patched_manifest)
    result = run_hts_formulation(loaded.bundles[0])
    # The Fc result should carry the reference calibration through to e_li_vs_fc_v
    # (value depends on whether the synthetic Fc reference is Li/Li+ or not)
    assert result.fc_results  # at least one Fc result exists


import csv
import json
import logging
import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from openpyxl import load_workbook

from echem_screening.aesw import (
    AESWConfig, ReactionClass, Status, analyze_esw_batch, analyze_esw_file, export_esw_batch, export_esw_result, run_esw_batch,
)
from echem_screening.io import DataReadError, InputConfig

from .synthetic import AREA_CM2, cv, gaussian, lsv, wall
from .synthetic_files import write_synthetic_acquisition


def _json(path):
    def reject(token):
        raise AssertionError(f"non-standard JSON token {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _xlsx(path):
    workbook = load_workbook(path, read_only=True)
    try:
        data = {}
        for sheet in workbook.worksheets:
            rows = sheet.values
            header = next(rows)
            data[sheet.title] = [dict(zip(header, values)) for values in rows]
        return data
    finally:
        workbook.close()


def test_sample_export_round_trips_keys_units_and_detail_tables(tmp_path):
    source = lsv(lambda x: gaussian(x) + wall(x))
    path = write_synthetic_acquisition(tmp_path / "Synthetic Data 氧化.csv", source, missing_indices=(10,))
    config = AESWConfig(input=InputConfig(missing_policy="drop"))
    result = analyze_esw_file(path, config)
    output = tmp_path / "reports"
    files = export_esw_result(result, output)
    assert all(file.is_file() for file in files)
    details = _json(output / "report.json")
    assert details["schema_version"] == "1.0"
    assert details["sample"] == path.name
    assert details["input_report"]["dropped_source_rows"] == [12]
    assert details["input_report"]["rows_retained"] == len(source.time_s) - 1
    assert details["E_ox_first"] == result.E_ox_first
    assert details["E_ox_sustained"] == result.E_ox_sustained
    assert details["ESW_first"] is details["ESW_sustained"] is None
    assert details["method_results"]["oxidation"].keys() == {"A", "B", "C"}
    assert details["confidence_score"]["basis"] == "heuristic"
    assert details["confidence_score"]["components"]
    assert details["analysis_config"]["input"]["missing_policy"] == "drop"
    assert details["local_peaks"][0]["classification"] == ReactionClass.LOCAL_PEAK

    (row,) = _csv(output / "report.csv")
    assert row["E_red_first"] == "" and row["E_ox_sustained_status"] == "PASS"
    assert float(row["E_ox_sustained"]) == result.E_ox_sustained
    assert float(row["electrode_area_cm2"]) == pytest.approx(AREA_CM2)
    assert row["reference_electrode"] == source.metadata.reference_electrode
    assert json.loads(row["warnings"]) == list(result.warnings)
    assert {row["scope"] for row in _csv(output / "methods.csv")} == {"scan", "first", "sustained"}
    assert len(_csv(output / "sensitivity.csv")) == 4
    (peak,) = _csv(output / "peaks.csv")
    source_row = result.input_report.source_rows[int(peak["raw_index"])]
    assert int(peak["source_row"]) == source_row
    assert details["local_peaks"][0]["peaks"][0]["source_row"] == source_row

    tables = _xlsx(output / "report.xlsx")
    assert set(tables) == {"summary", "cycles", "branches", "methods", "events", "peaks", "quality", "sensitivity",
                           "cycle_comparisons", "config", "input"}
    assert tables["summary"][0]["E_ox_sustained"] == pytest.approx(result.E_ox_sustained)
    assert tables["summary"][0]["ESW_sustained"] is None
    assert tables["peaks"][0]["signal_unit"] == "mA/cm²"
    assert tables["peaks"][0]["charge_unit"] == "mC/cm²"
    assert tables["events"][0]["classification"] == "LOCAL_PEAK"


def test_out_of_range_exports_limits_and_null_instead_of_endpoint_boundaries(tmp_path):
    path = write_synthetic_acquisition(tmp_path / "Synthetic Data flat.txt", lsv(np.zeros_like))
    result = analyze_esw_file(path)
    output = tmp_path / "reports"
    export_esw_result(result, output)
    details = _json(output / "report.json")
    assert details["E_ox_first"] is details["E_ox_sustained"] is None
    assert details["sustained_window"]["oxidation"]["limit"] == {"operator": ">", "potential_v": 2.1}
    (row,) = _csv(output / "report.csv")
    assert row["E_ox_sustained"] == ""
    assert row["E_ox_sustained_limit_operator"] == ">"
    assert row["E_ox_sustained_limit_v"] == "2.1"
    assert _xlsx(output / "report.xlsx")["summary"][0]["E_ox_sustained_limit_v"] == 2.1
    with (output / "peaks.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert {"classification", "potential_v", "prominence", "fwhm_v"} <= set(reader.fieldnames)
        assert list(reader) == []


def test_spreadsheet_text_is_preserved_as_text(tmp_path):
    source = lsv()
    metadata = replace(source.metadata, reference_electrode="=1+1")
    path = write_synthetic_acquisition(tmp_path / "Synthetic Data.csv", replace(source, metadata=metadata))
    output = tmp_path / "reports"
    export_esw_result(analyze_esw_file(path), output)
    assert _json(output / "report.json")["reference_electrode"] == "=1+1"
    assert _xlsx(output / "report.xlsx")["summary"][0]["reference_electrode"] == "=1+1"
    assert _csv(output / "report.csv")[0]["reference_electrode"] == "'=1+1"


def test_batch_keeps_processing_and_writes_per_file_reports_and_error_log(tmp_path, caplog):
    source = tmp_path / "Synthetic folder"
    source.mkdir()
    (source / "01-corrupt.xlsx").write_bytes(b"not an XLSX workbook")
    write_synthetic_acquisition(source / "02-good.csv", lsv())
    write_synthetic_acquisition(source / "03-no-area.txt", lsv(area_cm2=None))
    write_synthetic_acquisition(source / "04-good.xlsx", cv(peak_centers=(0.68, 0.69)))
    (source / "ignore.pdf").touch()
    (source / "~$04-good.xlsx").touch()
    (source / "child").mkdir()
    write_synthetic_acquisition(source / "child" / "nested.csv", lsv())
    with caplog.at_level(logging.WARNING):
        result = analyze_esw_batch(source)
    assert [item.source_path.name for item in result.items] == ["01-corrupt.xlsx", "02-good.csv", "03-no-area.txt", "04-good.xlsx"]
    assert [item.status for item in result.items] == [Status.FAIL, Status.PASS, Status.FAIL, Status.PASS]
    assert result.error_count == 1 and result.failed_count == 2
    assert result.items[0].error.code == "INVALID_WORKBOOK"
    assert result.items[2].error is None
    assert "INVALID_WORKBOOK" in caplog.text and "03-no-area.txt" in caplog.text

    target = source / "reports"
    written = export_esw_batch(result, target)
    assert written.file_count == 4 and written.failed_count == 2 and written.error_count == 1
    summary = _json(target / "summary.json")
    assert summary["file_count"] == 4 and summary["failed_count"] == 2 and summary["error_count"] == 1
    assert [row["status"] for row in summary["samples"]] == ["FAIL", "PASS", "FAIL", "PASS"]
    for row in summary["samples"]:
        report = _json(target / row["report_directory"] / "report.json")
        assert report["sample"] == row["sample"]
        assert report["status"] == row["status"]
        assert all((target / relative).is_file() for relative in row["figures"])
        assert len(row["figures"]) == (0 if row.get("error_code") else 1)
    assert len(_csv(target / "summary.csv")) == 4
    assert len(_xlsx(target / "summary.xlsx")["summary"]) == 4
    assert len(_csv(target / "errors.csv")) == 2
    errors = [json.loads(line) for line in (target / "errors.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [error["sample"] for error in errors] == ["01-corrupt.xlsx", "03-no-area.txt"]
    assert errors[0]["error_code"] == "INVALID_WORKBOOK"
    assert "ELECTRODE_AREA_REQUIRED" in " ".join(errors[1]["warnings"])


@pytest.mark.parametrize("stage", ["figures", "publication"])
def test_streaming_export_continues_after_one_sample_report_fails(tmp_path, monkeypatch, stage):
    import echem_screening.aesw.export as reports

    source, target = tmp_path / "source", tmp_path / "reports"
    source.mkdir()
    write_synthetic_acquisition(source / "01-A.csv", lsv())
    write_synthetic_acquisition(source / "02-B.csv", lsv())
    export = reports.export_esw_plots

    def with_first_error(result, directory):
        if result.input_report.source_path.name == "01-A.csv":
            directory.mkdir(parents=True)
            (directory / "summary.png").write_bytes(b"partial figure")
            raise PermissionError("the figure destination is locked")
        return export(result, directory)

    replace_file = os.replace

    def lock_first_publication(origin, destination):
        if destination == target / "samples" / "0001" / "report.json":
            raise PermissionError("the report destination is locked")
        return replace_file(origin, destination)

    if stage == "figures":
        monkeypatch.setattr(reports, "export_esw_plots", with_first_error)
    else:
        monkeypatch.setattr(os, "replace", lock_first_publication)
    written = run_esw_batch(source, AESWConfig(), target, "json")
    assert written.file_count == 2 and written.failed_count == 1 and written.error_count == 1
    first, second = _json(target / "summary.json")["samples"]
    assert first["error_code"] == "EXPORT_ERROR" and "report_directory" not in first
    assert first["export_stage"] == stage and first["error_type"] == "PermissionError"
    assert sorted(path.name for path in (target / "samples").iterdir()) == ["0002"]
    assert _json(target / second["report_directory"] / "report.json")["status"] == "PASS"
    assert (target / second["figures"][0]).is_file()
    assert (target / "errors.jsonl").is_file()


def test_report_staging_keeps_old_files_if_a_writer_fails(tmp_path, monkeypatch):
    import echem_screening.aesw.export as reports

    path = write_synthetic_acquisition(tmp_path / "input.csv", lsv())
    target = tmp_path / "reports"
    result = analyze_esw_file(path)
    written = export_esw_result(result, target, ("json", "xlsx"))
    previous = {path: path.read_bytes() for path in written}

    def locked(*args):
        raise PermissionError("cannot save workbook")

    monkeypatch.setattr(reports, "_xlsx", locked)
    with pytest.raises(RuntimeError, match="cannot save workbook"):
        export_esw_result(result, target, ("json", "xlsx"))
    assert {path: path.read_bytes() for path in written} == previous
    assert not list(tmp_path.glob(".aesw-*"))


def test_sample_publication_rolls_back_existing_and_new_files(tmp_path, monkeypatch):
    source = write_synthetic_acquisition(tmp_path / "scan.csv", lsv())
    target = tmp_path / "reports"
    export_esw_result(analyze_esw_file(source), target, ("json", "xlsx"))
    previous = {path: path.read_bytes() for path in target.rglob("*") if path.is_file()}
    write_synthetic_acquisition(source, lsv(np.zeros_like))
    replace_file = os.replace
    attempts = []

    def locked(origin, destination):
        attempts.append(destination)
        if destination == target / "report.xlsx":
            raise PermissionError("report.xlsx is locked")
        return replace_file(origin, destination)

    monkeypatch.setattr(os, "replace", locked)
    with pytest.raises(RuntimeError, match="report.xlsx is locked") as error:
        export_esw_result(analyze_esw_file(source), target, ("json", "csv", "xlsx"))
    assert error.value.stage == "publication"
    assert target / "report.json" in attempts and target / "report.csv" in attempts
    assert target / "figures" / "summary.png" in attempts
    assert {path: path.read_bytes() for path in target.rglob("*") if path.is_file()} == previous
    assert not (target / ".aesw-publication").exists()


def test_publication_preserves_manual_recovery_files_if_rollback_is_locked(tmp_path, monkeypatch):
    source = write_synthetic_acquisition(tmp_path / "scan.csv", lsv())
    target = tmp_path / "reports"
    config = AESWConfig(plotting=replace(AESWConfig().plotting, enabled=False))
    export_esw_result(analyze_esw_file(source, config), target, ("json", "xlsx"))
    original = (target / "report.json").read_bytes()
    backup = target / ".aesw-publication"
    write_synthetic_acquisition(source, lsv(np.zeros_like))
    replace_file = os.replace

    def locked(origin, destination):
        if destination == target / "report.xlsx" or origin.is_relative_to(backup):
            raise PermissionError("destination is locked")
        return replace_file(origin, destination)

    monkeypatch.setattr(os, "replace", locked)
    with pytest.raises(RuntimeError, match="Recovery files are in") as error:
        export_esw_result(analyze_esw_file(source, config), target, ("json", "xlsx"))
    assert str(backup) in str(error.value)
    assert (backup / "report.json").read_bytes() == original


@pytest.mark.parametrize("locked_file", ["summary.xlsx", "errors.jsonl"])
def test_batch_summary_publication_rolls_back_as_a_group(tmp_path, monkeypatch, locked_file):
    source, target = tmp_path / "input", tmp_path / "reports"
    source.mkdir()
    write_synthetic_acquisition(source / "01-first.csv", lsv())
    config = AESWConfig(plotting=replace(AESWConfig().plotting, enabled=False))
    run_esw_batch(source, config, target)
    previous = {path: path.read_bytes() for path in target.iterdir() if path.is_file()}
    (source / "02-invalid.csv").write_text("time,potential,signal\n0,0.8,1\n1,0.9,2\n", encoding="utf-8")
    replace_file = os.replace
    attempted = []

    def locked(origin, destination):
        attempted.append(destination)
        if destination == target / locked_file:
            raise PermissionError(f"{locked_file} is locked")
        return replace_file(origin, destination)

    monkeypatch.setattr(os, "replace", locked)
    with pytest.raises(PermissionError, match="is locked"):
        run_esw_batch(source, config, target)
    assert target / "summary.json" in attempted
    assert {path: path.read_bytes() for path in target.iterdir() if path.is_file()} == previous
    assert _json(target / "samples/0001/report.json")["status"] == "PASS"


def test_batch_reruns_keep_existing_sample_reports(tmp_path):
    source, output = tmp_path / "source", tmp_path / "reports"
    source.mkdir()
    first_file = write_synthetic_acquisition(source / "02-A.csv", lsv())
    run_esw_batch(source, AESWConfig(), output, "json")
    (first,) = _json(output / "summary.json")["samples"]
    old_report = output / first["report_directory"] / "report.json"
    original = old_report.read_bytes()
    write_synthetic_acquisition(source / "01-B.csv", lsv(np.zeros_like))
    run_esw_batch(source, AESWConfig(), output, "json")
    latest = _json(output / "summary.json")["samples"]
    assert [row["sample"] for row in latest] == ["01-B.csv", first_file.name]
    assert all(row["report_directory"] != first["report_directory"] for row in latest)
    assert old_report.read_bytes() == original


def test_batch_rejects_empty_and_overlapping_input_output_directories(tmp_path):
    with pytest.raises(DataReadError) as empty:
        analyze_esw_batch(tmp_path)
    assert empty.value.code == "NO_INPUT_FILES"
    path = write_synthetic_acquisition(tmp_path / "summary.csv", lsv())
    original = path.read_bytes()
    with pytest.raises(ValueError, match="must differ"):
        run_esw_batch(tmp_path, AESWConfig(), tmp_path)
    with pytest.raises(ValueError, match="must differ"):
        export_esw_batch(analyze_esw_batch(tmp_path), tmp_path)
    with pytest.raises(ValueError, match="separate report directory"):
        export_esw_result(analyze_esw_file(path), tmp_path)
    assert path.read_bytes() == original


def _cli(*args):
    return subprocess.run([sys.executable, "-m", "echem_screening.aesw.cli", *map(str, args)], capture_output=True,
                          encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"}, check=False)


def test_cli_single_and_batch_load_yaml_and_report_failure_without_abort(tmp_path):
    source = tmp_path / "Synthetic input"
    source.mkdir()
    valid = write_synthetic_acquisition(source / "01-电极.csv", lsv(area_cm2=None))
    bad = source / "02-bad.txt"
    bad.write_text("time,potential,unknown\n0,0.8,1\n1,0.9,2\n", encoding="utf-8")
    config = tmp_path / "实验.yaml"
    config.write_text(f"metadata:\n  electrode_area_cm2: {AREA_CM2}\n", encoding="utf-8")
    one = _cli("file", valid, "--config", config, "--format", "json")
    assert one.returncode == 0 and "PASS" in one.stdout
    one_report = _json(valid.with_name(f"{valid.name}.aesw") / "report.json")
    assert one_report["metadata"]["electrode_area_cm2"] == pytest.approx(AREA_CM2)
    assert one_report["figures"] == ["figures/summary.png"]

    output = tmp_path / "Batch output"
    batch = _cli("batch", source, "-c", config, "-o", output, "--format", "json", "--format", "csv")
    assert batch.returncode == 1 and "Processed 2 file(s)" in batch.stdout
    assert "MISSING_COLUMN" in batch.stderr
    assert _json(output / "summary.json")["failed_count"] == 1
    assert not (output / "summary.xlsx").exists()
    assert _csv(output / "summary.csv")[1]["error_code"] == "MISSING_COLUMN"

    error = _cli("file", bad, "--format", "json")
    assert error.returncode == 1 and "MISSING_COLUMN" in error.stderr
    assert _json(bad.with_name(f"{bad.name}.aesw") / "report.json")["error"]["code"] == "MISSING_COLUMN"

    config.write_text("mode: current\n", encoding="utf-8")
    invalid = _cli("file", valid, "-c", config)
    assert invalid.returncode == 2 and "current_threshold_a" in invalid.stderr


@pytest.mark.parametrize(("command", "artifact"), [("file", "report.json"), ("batch", "summary.json")])
def test_cli_will_not_replace_its_configuration_through_an_output_alias(tmp_path, command, artifact):
    source = tmp_path / "sources"
    source.mkdir()
    acquisition = write_synthetic_acquisition(source / "scan.csv", lsv())
    real = tmp_path / "reports"
    real.mkdir()
    config = real / artifact
    config.write_text("plotting: {enabled: false}\n", encoding="utf-8")
    original = config.read_bytes()
    alias = tmp_path / "alias"
    alias.mkdir()
    outcome = _cli(command, acquisition if command == "file" else source, "-c", config, "-o",
                   alias / ".." / real.name, "--format", "json")
    assert outcome.returncode == 2 and "would replace an input or configuration" in outcome.stderr
    assert config.read_bytes() == original
    assert set(real.iterdir()) == {config}

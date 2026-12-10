"""Manifest, report and console-interface tests for the Fc stage-one kernel.

All acquisitions are produced by `tests/fc_simulator.py`, so every input here is
**simulated data**. These tests check the file contract and the audit trail, not
the electrochemistry of any real sample.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from echem_screening.fc import FcConfig, FcDataset, FcMetadata, FcTrace, analyze_fc_peaks, load_fc_config
from echem_screening.fc.cli import main
from echem_screening.fc.export import (
    SCORE_BASIS, config_dict, default_config_yaml, report_payload, report_text, write_fc_report,
)
from echem_screening.fc.figures import export_fc_plots, plot_fc
from echem_screening.fc.manifest import (
    FcManifestError, load_dataset, load_manifest, shared_metadata,
)

from .fc_simulator import Electrode, Scan, ferrocene, simulate_cv

ELECTRODE = Electrode(area_cm2=0.0707, reference_electrode="Ag/Ag+")
REPOSITORY = Path(__file__).resolve().parents[1]


def write_acquisition(path: Path, concentration_mm: float, *, rate: float = 0.050,
                      current_unit: str = "A", reference: str | None = None) -> Path:
    """Write one simulated CV as an instrument-style CSV.

    The header declares the current unit, so the shared reader performs the same
    conversion it would for a real export.
    """
    species = () if concentration_mm == 0 else (ferrocene(concentration_mm=concentration_mm),)
    data = simulate_cv(species, Scan(step_v=0.002, scan_rate_v_s=rate), ELECTRODE)
    scale = 1.0 if current_unit == "A" else 1_000.0
    header = f"Time (s),Potential (V),Current ({current_unit}),Scan rate (V/s),Electrode area (cm2)"
    trailer = f",{rate:.12g},{ELECTRODE.area_cm2:.12g}"
    if reference is not None:
        header += ",Reference electrode"
        trailer += f",{reference}"
    lines = [header]
    for time_s, potential_v, current_a in zip(data.time_s, data.potential_v, data.current_a):
        lines.append(f"{time_s:.12g},{potential_v:.12g},{current_a * scale:.12g}{trailer}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_manifest(path: Path, entries: list[dict], **top) -> Path:
    document = {"formulation_id": "F1", "traces": entries}
    document.update(top)
    body = []
    for key, value in document.items():
        if key == "traces":
            body.append("traces:")
            for entry in value:
                first = True
                for name, item in entry.items():
                    if isinstance(item, dict):
                        body.append(f"  - {name}:" if first else f"    {name}:")
                        for inner, detail in item.items():
                            body.append(f"      {inner}: {detail}")
                    else:
                        body.append(f"  - {name}: {item}" if first else f"    {name}: {item}")
                    first = False
        elif isinstance(value, dict):
            body.append(f"{key}:")
            for name, item in value.items():
                body.append(f"  {name}: {item}")
        else:
            body.append(f"{key}: {value}")
    path.write_text("\n".join(body) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- configuration file


def test_shipped_default_configuration_matches_the_code():
    """`configs/fc.default.yaml` must not drift away from the dataclass defaults."""
    shipped = load_fc_config(REPOSITORY / "configs" / "fc.default.yaml")
    assert shipped == FcConfig()


def test_configuration_template_round_trips():
    config = FcConfig()
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        path = Path(directory) / "fc.yaml"
        path.write_text(default_config_yaml(), encoding="utf-8")
        assert load_fc_config(path) == config


def test_config_dict_is_json_safe():
    payload = config_dict(FcConfig())
    json.dumps(payload, allow_nan=False)
    assert payload["mode"] == "current_density"
    assert payload["scoring"]["weights"]["concentration"] == pytest.approx(0.35)
    assert payload["scoring"]["level_caps"][0] == pytest.approx(0.55)


# --------------------------------------------------------------------------- manifest


def test_manifest_resolves_paths_relative_to_itself(tmp_path):
    data = write_acquisition(tmp_path / "fc.csv", 1.0)
    manifest = write_manifest(tmp_path / "dummy.yaml", [], formulation_id="F1")
    manifest.unlink()
    write_manifest(manifest, [{"path": data.name, "fc_concentration_mm": 1.0}])
    parsed = load_manifest(manifest)
    assert parsed.traces[0].path == data.resolve()
    assert parsed.traces[0].trace_id == "fc"
    assert parsed.traces[0].fc.fc_concentration_mm == pytest.approx(1.0)


def test_manifest_defaults_are_overridden_per_trace(tmp_path):
    write_acquisition(tmp_path / "a.csv", 1.0)
    write_acquisition(tmp_path / "b.csv", 2.0)
    manifest = write_manifest(
        tmp_path / "m.yaml",
        [{"path": "a.csv", "fc_concentration_mm": 1.0},
         {"path": "b.csv", "fc_concentration_mm": 2.0}],
        defaults={"temperature_k": 298.15, "solvent_id": "EC-DMC"},
    )
    parsed = load_manifest(manifest)
    assert [item.fc.temperature_k for item in parsed.traces] == [298.15, 298.15]
    assert parsed.traces[1].fc.fc_concentration_mm == pytest.approx(2.0)


def test_manifest_rejects_unknown_keys(tmp_path):
    write_acquisition(tmp_path / "a.csv", 1.0)
    manifest = write_manifest(tmp_path / "m.yaml", [{"path": "a.csv"}], surplus=1)
    with pytest.raises(FcManifestError) as error:
        load_manifest(manifest)
    assert "surplus" in str(error.value)


def test_manifest_rejects_duplicate_trace_ids(tmp_path):
    write_acquisition(tmp_path / "a.csv", 1.0)
    manifest = write_manifest(
        tmp_path / "m.yaml",
        [{"path": "a.csv", "id": "same"}, {"path": "a.csv", "id": "same"}],
    )
    with pytest.raises(FcManifestError) as error:
        load_manifest(manifest)
    assert error.value.code == "FC_MANIFEST_DUPLICATE_TRACE"


def test_manifest_requires_formulation_and_traces(tmp_path):
    path = tmp_path / "m.yaml"
    path.write_text("sample_id: S1\n", encoding="utf-8")
    with pytest.raises(FcManifestError):
        load_manifest(path)
    path.write_text("formulation_id: F1\ntraces: []\n", encoding="utf-8")
    with pytest.raises(FcManifestError):
        load_manifest(path)


def test_manifest_rejects_an_unknown_primary_trace(tmp_path):
    write_acquisition(tmp_path / "a.csv", 1.0)
    manifest = write_manifest(tmp_path / "m.yaml", [{"path": "a.csv"}], primary_trace_id="missing")
    with pytest.raises(FcManifestError):
        load_manifest(manifest)


def test_missing_acquisition_is_a_data_error(tmp_path):
    manifest = write_manifest(tmp_path / "m.yaml", [{"path": "absent.csv"}])
    parsed = load_manifest(manifest)
    with pytest.raises(FcManifestError) as error:
        load_dataset(parsed, FcConfig())
    assert error.value.code == "FC_MANIFEST_MISSING_FILE"


def test_dataset_reads_units_and_metadata(tmp_path):
    write_acquisition(tmp_path / "a.csv", 1.0, current_unit="mA")
    manifest = write_manifest(tmp_path / "m.yaml", [{"path": "a.csv", "fc_concentration_mm": 1.0}])
    dataset, reports = load_dataset(load_manifest(manifest), FcConfig())
    assert len(dataset.traces) == 1
    assert reports[0].source_units["current"] in {"ma", "mA", "milliampere"}
    assert dataset.traces[0].metadata.electrode_area_cm2 == pytest.approx(ELECTRODE.area_cm2)
    assert dataset.traces[0].metadata.scan_rate_v_s == pytest.approx(0.050)
    # Peak current: 0.268 mA/cm² over 0.0707 cm² is about 1.9e-5 A.
    assert float(np.max(np.abs(dataset.traces[0].data.current_a))) == pytest.approx(1.9e-5, rel=0.10)


def test_mixed_references_are_rejected_before_analysis(tmp_path):
    write_acquisition(tmp_path / "a.csv", 1.0, reference="Ag/Ag+")
    write_acquisition(tmp_path / "b.csv", 0.0, reference="Ag/AgCl")
    manifest = write_manifest(
        tmp_path / "m.yaml",
        [{"path": "a.csv", "fc_concentration_mm": 1.0},
         {"path": "b.csv", "fc_concentration_mm": 0.0}],
    )
    dataset, _ = load_dataset(load_manifest(manifest), FcConfig())
    with pytest.raises(FcManifestError) as error:
        shared_metadata(dataset, FcConfig())
    assert error.value.code == "FC_MANIFEST_REFERENCE_MISMATCH"


def test_agreeing_references_are_accepted(tmp_path):
    write_acquisition(tmp_path / "a.csv", 1.0, reference="Ag/Ag+")
    write_acquisition(tmp_path / "b.csv", 0.0, reference="Ag/Ag+")
    manifest = write_manifest(
        tmp_path / "m.yaml",
        [{"path": "a.csv", "fc_concentration_mm": 1.0},
         {"path": "b.csv", "fc_concentration_mm": 0.0}],
    )
    dataset, _ = load_dataset(load_manifest(manifest), FcConfig())
    assert shared_metadata(dataset, FcConfig()).reference_electrode == "Ag/Ag+"


# --------------------------------------------------------------------------- report


def full_dataset(tmp_path: Path):
    """One blank plus a three-level concentration series, all simulated."""
    entries = []
    for name, concentration in (("blank", 0.0), ("c05", 0.5), ("c10", 1.0), ("c20", 2.0)):
        write_acquisition(tmp_path / f"{name}.csv", concentration)
        entries.append({"path": f"{name}.csv", "id": name, "fc_concentration_mm": concentration})
    manifest = write_manifest(tmp_path / "m.yaml", entries, sample_id="S1")
    dataset, reports = load_dataset(load_manifest(manifest), FcConfig())
    from echem_screening.fc import analyze_fc_peaks

    return analyze_fc_peaks(dataset, FcConfig()), reports


def test_report_states_the_score_is_not_a_probability(tmp_path):
    result, reports = full_dataset(tmp_path)
    payload = report_payload(result, reports)
    assert payload["schema_version"]
    assert payload["module"] == "fc"
    assert payload["confidence_basis"] == SCORE_BASIS
    assert "not a statistical probability" in payload["confidence_basis"].lower()
    assert payload["status"] == result.status.value


def test_report_lists_every_candidate_with_its_evidence(tmp_path):
    result, reports = full_dataset(tmp_path)
    payload = report_payload(result, reports)
    assert payload["candidates"]
    assert len(payload["candidates"]) == len(result.candidate_scores)
    weights = FcConfig().scoring.weights
    expected = {"concentration", "blank", "pairing", "signal_quality", "repeatability", "scan_rate"}
    for candidate in payload["candidates"]:
        breakdown = candidate["score_breakdown"]
        assert {item["name"] for item in breakdown["items"]} == expected
        assert sum(item["weight"] for item in breakdown["items"]) == pytest.approx(
            weights.concentration + weights.blank + weights.pairing + weights.signal_quality
            + weights.repeatability + weights.scan_rate
        )
        assert breakdown["level_cap"] >= breakdown["score"] - 1e-12
        for item in breakdown["items"]:
            if item["state"] == "NOT_PROVIDED":
                assert item["score"] is None or item["score"] == 0.0
    assert [item["rank"] for item in payload["candidates"]] == list(range(1, len(payload["candidates"]) + 1))


def test_report_does_not_embed_raw_signal_arrays(tmp_path):
    result, reports = full_dataset(tmp_path)
    text = report_text(result, reports)
    payload = json.loads(text)
    assert payload["blank"]["difference"]["oxidation"]["n_points"] > 100
    assert "native_peaks" in payload
    assert text.count("\n") < 20_000, "the report must stay reviewable, not carry the raw traces"


def test_report_refuses_to_overwrite_an_input(tmp_path):
    result, reports = full_dataset(tmp_path)
    source = tmp_path / "c10.csv"
    with pytest.raises(ValueError):
        write_fc_report(result, source, protected={source.resolve()}, inputs=reports)


def test_report_is_written_atomically(tmp_path):
    result, reports = full_dataset(tmp_path)
    destination = tmp_path / "out" / "report.json"
    written = write_fc_report(result, destination, inputs=reports)
    assert written == destination
    assert json.loads(destination.read_text(encoding="utf-8"))["module"] == "fc"


# --------------------------------------------------------------------------- console


def test_figures_are_opt_in(tmp_path):
    """The report is the primary artifact; a figure is written on request only."""
    result, _ = full_dataset(tmp_path)
    assert result.analysis_config.plotting.enabled is False
    assert export_fc_plots(result, tmp_path / "figures") == ()
    assert not (tmp_path / "figures").exists()


def test_the_summary_figure_is_written_on_request(tmp_path):
    result, _ = full_dataset(tmp_path)
    written = export_fc_plots(result, tmp_path / "figures", formats=("png", "svg"))
    assert {path.suffix for path in written} == {".png", ".svg"}
    for path in written:
        assert path.is_file() and path.stat().st_size > 5_000


def test_the_figure_has_one_panel_per_question(tmp_path):
    result, _ = full_dataset(tmp_path)
    figure = plot_fc(result)
    assert len(figure.axes) == 2
    assert figure.axes[0].get_title(loc="left").startswith("Background")
    assert figure.axes[1].get_title(loc="left").startswith("Blank difference")
    figure.clear()


def test_the_figure_survives_a_dataset_without_a_blank():
    """A missing blank must degrade the panel, not raise."""
    data = simulate_cv((ferrocene(concentration_mm=1.0),),
                       Scan(step_v=0.002, scan_rate_v_s=0.050), ELECTRODE)
    item = FcTrace("a", data, FcMetadata(
        formulation_id="F1", fc_concentration_mm=1.0, temperature_k=298.15, solvent_id="EC-DMC",
        dilution_fraction=0.005, electrode_preparation="polished",
    ))
    result = analyze_fc_peaks(FcDataset("F1", (item,)), FcConfig())
    figure = plot_fc(result)
    assert len(figure.axes) == 2
    assert "no comparable blank" in figure.axes[1].texts[0].get_text()
    figure.clear()


def test_cli_analyze_writes_a_report(tmp_path, capsys):
    entries = []
    for name, concentration in (("blank", 0.0), ("c10", 1.0)):
        write_acquisition(tmp_path / f"{name}.csv", concentration)
        entries.append({"path": f"{name}.csv", "id": name, "fc_concentration_mm": concentration})
    manifest = write_manifest(tmp_path / "m.yaml", entries)
    code = main(["analyze", str(manifest)])
    assert code == 0
    destination = manifest.with_name("m.fc.json")
    assert destination.is_file()
    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload["status"] == "PROVISIONAL"
    assert payload["midpoint"]["e_half_v"] is None
    assert payload["midpoint"]["e_half_released"] is False
    assert "PROVISIONAL" in capsys.readouterr().out


def test_cli_can_write_to_standard_output(tmp_path, capsys):
    write_acquisition(tmp_path / "a.csv", 1.0)
    manifest = write_manifest(tmp_path / "m.yaml", [{"path": "a.csv", "fc_concentration_mm": 1.0}])
    assert main(["analyze", str(manifest), "-o", "-"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["module"] == "fc"
    assert payload["status"] == "FAIL"
    assert captured.err, "the human summary goes to standard error when the report takes standard output"


def test_cli_reports_a_missing_manifest_as_a_setup_error(tmp_path, capsys):
    code = main(["analyze", str(tmp_path / "absent.yaml")])
    assert code == 2
    assert "FC_MANIFEST_UNREADABLE" in capsys.readouterr().err


def test_cli_can_write_the_figure(tmp_path, capsys):
    write_acquisition(tmp_path / "a.csv", 1.0)
    manifest = write_manifest(tmp_path / "m.yaml", [{"path": "a.csv", "fc_concentration_mm": 1.0}])
    assert main(["analyze", str(manifest), "--figures"]) == 0
    figure = tmp_path / "fc_summary.png"
    assert figure.is_file() and figure.stat().st_size > 5_000
    assert "Figure:" in capsys.readouterr().out


def test_cli_config_command_writes_the_default_file(tmp_path):
    destination = tmp_path / "fc.yaml"
    assert main(["config", "-o", str(destination)]) == 0
    assert load_fc_config(destination) == FcConfig()


def test_cli_stops_on_a_reference_mismatch(tmp_path, capsys):
    write_acquisition(tmp_path / "a.csv", 1.0, reference="Ag/Ag+")
    write_acquisition(tmp_path / "b.csv", 0.0, reference="Ag/AgCl")
    manifest = write_manifest(
        tmp_path / "m.yaml",
        [{"path": "a.csv", "fc_concentration_mm": 1.0},
         {"path": "b.csv", "fc_concentration_mm": 0.0}],
    )
    assert main(["analyze", str(manifest)]) == 2
    assert "FC_MANIFEST_REFERENCE_MISMATCH" in capsys.readouterr().err
    assert not manifest.with_name("m.fc.json").exists(), "no report may be published for a mixed dataset"

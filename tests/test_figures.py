import json
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from matplotlib import image, rcParams

from echem_screening.aesw import (
    AESWConfig, PlotConfig, PlotKind, Status, analyze_esw, analyze_esw_file, export_esw_plots, export_esw_result, load_config,
    plot_esw,
)
from echem_screening.aesw.config import ThresholdConfig
from echem_screening.aesw.preprocess import current_derivative
from echem_screening.preprocess import ScanDirection

from .synthetic import AREA_CM2, cv, gaussian, lsv, wall


def test_default_summary_contains_data_method_traces_and_window_artists(tmp_path):
    result = analyze_esw(cv(peak_centers=(0.68, 0.69)))
    figure = plot_esw(result)
    try:
        assert len(figure.axes) == 8
        assert all(result.reference_electrode in axis.get_xlabel() for axis in figure.axes[:7])
        assert figure.axes[0].get_ylabel() == "Measured current (A)"
        assert "mA/cm²" in figure.axes[2].get_ylabel()
        branch = result.cycles[0].branches[0]
        red = result.cycles[0].branches[1]
        threshold_lines = figure.axes[2].lines
        assert any(line.get_label().startswith("Ox threshold") and line.get_ydata()[0] == 0.1 for line in threshold_lines)
        assert any(line.get_label().startswith("Red threshold") and line.get_ydata()[0] == -0.1 for line in threshold_lines)
        assert figure.axes[2].patches
        derivative_lines = figure.axes[3].lines
        for direction, item in (("Ox", branch), ("Red", red)):
            line = next(line for line in derivative_lines if line.get_label() == direction)
            np.testing.assert_array_equal(line.get_ydata(), current_derivative(item.prepared))
        assert figure.axes[3].get_ylim()[1] < np.max(current_derivative(red.prepared))
        assert any("Edge extremes marked" in item.get_text() for item in figure.axes[3].texts)
        tangent_lines = figure.axes[4].lines
        assert any("sustained C" in line.get_label() for line in tangent_lines)
        assert any("R²" in annotation.get_text() for annotation in figure.axes[4].texts)
        assert any("Local peak apex" == line.get_label() for line in figure.axes[5].lines)
        assert "Width 0.090 V" in {item.get_text() for item in figure.axes[6].texts}
        assert "Width 0.433 V" in {item.get_text() for item in figure.axes[6].texts}
        assert any("Heuristic quality score" == item.get_text() for item in figure.axes[7].texts)
        assert all(line.get_linestyle() == "-" for line in figure.axes[7].lines)
        assert all("[U+000A]" not in annotation.get_text() for annotation in figure.texts)
    finally:
        figure.clear()
    files = export_esw_result(result, tmp_path, "json")
    assert len(files) == 2
    assert [path.name for path in files if path.suffix == ".png"] == ["summary.png"]
    png = image.imread(tmp_path / "figures" / "summary.png")
    assert png.shape[0] > 1800 and png.shape[1] > 1800
    np.testing.assert_array_equal(png[:, :, 0], png[:, :, 1])
    np.testing.assert_array_equal(png[:, :, 1], png[:, :, 2])
    derivative = plot_esw(result, PlotKind.DERIVATIVE)
    try:
        assert derivative.axes[0].get_ylim()[1] > np.max(current_derivative(red.prepared))
    finally:
        derivative.clear()


def test_research_mode_writes_ten_plots_and_summary_in_png_svg_pdf(tmp_path):
    config = AESWConfig(plotting=PlotConfig(export_individual_plots=True, formats=("png", "svg", "pdf"), dpi=85))
    result = analyze_esw(cv(peak_centers=(0.68, 0.69)), config)
    font_before = list(rcParams["font.family"])
    paths = export_esw_plots(result, tmp_path)
    assert len(paths) == 33
    assert {path.stem for path in paths} == {item.value for item in PlotKind}
    assert list(rcParams["font.family"]) == font_before
    for path in paths:
        if path.suffix == ".png":
            assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        elif path.suffix == ".pdf":
            assert path.read_bytes().startswith(b"%PDF")
        else:
            root = ElementTree.parse(path).getroot()
            assert root.tag.endswith("}svg")
            text = " ".join(root.itertext())
            assert "Li/Li+ (synthetic reference)" in text
            assert "PASS" in text


def test_out_of_range_and_ambiguous_candidates_have_different_markers():
    reduction = analyze_esw(lsv(np.zeros_like, direction=ScanDirection.REDUCTION, stop_v=1.0))
    assert reduction.status is Status.OUT_OF_RANGE
    windows = plot_esw(reduction, "windows")
    ax = windows.axes[0]
    assert any("Red <-0.200 V" in item.get_text() for item in ax.texts)
    assert sum(getattr(item, "arrow_patch", None) is not None for item in ax.texts) == 2
    assert not ax.lines
    windows.clear()
    overlap = analyze_esw(lsv(lambda x: wall(x, start=0.69, slope=9.0) + gaussian(x, center=0.7967, sigma=0.019, height=0.22)))
    assert overlap.status is Status.REVIEW
    windows = plot_esw(overlap, PlotKind.WINDOWS)
    assert all(line.get_marker() == "D" for line in windows.axes[0].lines)
    assert all(boundary.potential_v is None for boundary in (overlap.first_window.oxidation, overlap.sustained_window.oxidation))
    assert any("candidate" in item.get_text() for item in windows.axes[0].texts)
    assert any("local peak overlaps" in item.get_text() or "curvature" in item.get_text() for item in windows.texts)
    windows.clear()


def test_missing_area_and_flat_potential_keep_raw_ampere_diagnostics(tmp_path):
    data = lsv(area_cm2=None)
    for acquisition in (data, replace(data, potential_v=np.full_like(data.potential_v, 0.8))):
        result = analyze_esw(acquisition)
        assert result.status is Status.FAIL
        figure = plot_esw(result)
        np.testing.assert_array_equal(figure.axes[0].lines[0].get_ydata(), acquisition.current_a)
        assert figure.axes[0].get_ylabel() == "Measured current (A)"
        assert any("unavailable" in label.get_text() for label in figure.axes[1].texts)
        figure.clear()
    runtime_result = analyze_esw(data, AESWConfig(mode="current", threshold=ThresholdConfig(current_threshold_a=0.1 * AREA_CM2 / 1000)))
    picture = plot_esw(runtime_result, PlotKind.SENSITIVITY)
    assert "(A)" in picture.axes[0].get_xlabel()
    assert "mA/cm²" not in picture.axes[0].get_xlabel()
    picture.clear()
    assert (export_esw_plots(runtime_result, tmp_path, plots="sensitivity", formats="svg")[0]).is_file()


def test_configurable_report_toggle_allows_standalone_plotting(tmp_path):
    yaml_file = tmp_path / "plot.yaml"
    yaml_file.write_text("plotting:\n  enabled: false\n  export_individual_plots: true\n  formats: [svg, pdf]\n  dpi: 90\n", encoding="utf-8")
    config = load_config(yaml_file)
    result = analyze_esw(lsv(), config)
    root = tmp_path / "report"
    assert export_esw_result(result, root, "json") == (root / "report.json",)
    paths = export_esw_plots(result, tmp_path / "paper", plots=("derivative", "tangent"))
    assert {path.name for path in paths} == {"derivative.svg", "derivative.pdf", "tangent.svg", "tangent.pdf"}
    with pytest.raises(ValueError, match="at least one plot"):
        export_esw_plots(result, root, plots=[])


def test_windows_do_not_fill_incomparable_scans_and_cycles_include_every_trace():
    different_rates = analyze_esw(cv(peak_centers=(0.68, 0.69), reverse_rate=0.18))
    window = plot_esw(different_rates, PlotKind.WINDOWS)
    try:
        assert len(window.axes[0].collections) == 2  # The two gray coverage baselines.
        assert len(window.axes[0].lines) == 4
        assert {line.get_marker() for line in window.axes[0].lines} == {"|"}
        assert "Width unavailable (see report)" in {text.get_text() for text in window.axes[0].texts}
    finally:
        window.clear()

    acquisition = cv(peak_heights=(0.72,) * 9, peak_centers=(0.68,) * 9,
                     wall_starts=(0.95,) * 9, wall_slopes=(4.0,) * 9)
    result = analyze_esw(acquisition)
    cycles = plot_esw(result, PlotKind.CYCLES)
    try:
        assert len(cycles.axes[0].lines) == 2 * len(result.cycles)
        assert "9 cycles · 8 labeled" in {text.get_text() for text in cycles.axes[0].texts}
    finally:
        cycles.clear()


def test_checked_in_example_acquisitions_reproduce_report_statuses():
    project = Path(__file__).resolve().parents[1]
    files = sorted((project / "examples" / "data").glob("*Synthetic_Data*"))
    assert len(files) == 3
    assert [analyze_esw_file(path).status for path in files] == [Status.PASS, Status.REVIEW, Status.OUT_OF_RANGE]
    sample_root = project / "examples" / "results"
    summary = json.loads((sample_root / "batch" / "summary.json").read_text(encoding="utf-8"))
    assert summary["directory"] == "data"
    for sample in summary["samples"]:
        assert (project / "examples" / sample["source_path"]).is_file()
        assert len(sample["figures"]) == 1
        assert all((sample_root / "batch" / relative).is_file() for relative in sample["figures"])
    research = json.loads((sample_root / "research" / "report.json").read_text(encoding="utf-8"))
    assert len(research["figures"]) == 33
    assert all((sample_root / "research" / relative).is_file() for relative in research["figures"])

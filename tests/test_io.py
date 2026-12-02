from dataclasses import replace

import numpy as np
import pytest
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference

from echem_screening.aesw import AESWConfig, analyze_esw_file, load_config
from echem_screening.io import (
    ColumnMapping, DataReadError, ExperimentMetadata, InputConfig, InputUnits, IRCompensationStatus, read_electrochem_file,
)

from .synthetic import AREA_CM2, lsv
from .synthetic_files import write_synthetic_acquisition


@pytest.mark.parametrize("suffix, delimiter, encoding", [
    (".CSV", ",", "utf-8-sig"), (".txt", ";", "utf-16"), (".xlsx", None, None),
])
def test_shared_reader_converts_instrument_units_and_retains_metadata(tmp_path, suffix, delimiter, encoding):
    source = lsv()
    meta = replace(source.metadata, ocp_v=-0.212, uncompensated_resistance_ohm=12.5,
                   ir_compensation_status=IRCompensationStatus.APPLIED)
    path = write_synthetic_acquisition(tmp_path / f"Synthetic Data 电解液{suffix}", replace(source, metadata=meta))
    loaded = read_electrochem_file(path)
    np.testing.assert_allclose(loaded.data.time_s, source.time_s, rtol=1e-14)
    np.testing.assert_allclose(loaded.data.potential_v, source.potential_v, rtol=1e-14)
    np.testing.assert_allclose(loaded.data.current_a, source.current_a, rtol=1e-14)
    assert loaded.data.metadata == meta
    assert loaded.report.delimiter == delimiter
    assert loaded.report.encoding == encoding
    assert loaded.report.sheet == ("Acquisition" if suffix == ".xlsx" else None)
    assert loaded.report.source_rows[:3] == (2, 3, 4)
    assert loaded.report.source_units["electrode_area"] == "mm2"
    assert loaded.report.source_units["uncompensated_resistance"] == "kΩ"


@pytest.mark.parametrize("delimiter, content", [
    ("\t", "时间\t电位\t电流\n0\t800\t10\n250\t801\t12\n"),
    ("|", "时间|电位|电流\n0|800|10\n250|801|12\n"),
    ("whitespace", "时间 (ms)   电位 (mV)   电流 (uA)\n0  800    10\n250   801   12\n"),
])
def test_detects_chinese_gb18030_and_separator_variants(tmp_path, delimiter, content):
    path = tmp_path / "仪器导出.txt"
    path.write_bytes(content.encode("gb18030"))
    loaded = read_electrochem_file(path, InputConfig(units=InputUnits(time="ms", potential="mV", current="µA")))
    assert loaded.report.delimiter == delimiter
    assert loaded.report.encoding == "gb18030"
    assert loaded.data.time_s.tolist() == [0, 0.25]
    assert loaded.data.potential_v.tolist() == [0.8, 0.801]
    assert loaded.data.current_a.tolist() == pytest.approx([1e-5, 1.2e-5])


def test_yaml_names_columns_and_decimal_with_skipped_preamble(tmp_path):
    path = tmp_path / "Synthetic Data custom.txt"
    path.write_text('Synthetic Data\nInstrument log\n"clock, ticks";VoltAxis;Response\n0;820,5;10,0\n125;822,5;13,5\n', encoding="utf-8")
    cfg = tmp_path / "read.yaml"
    cfg.write_text('''input:
  columns:
    time: "clock, ticks"
    potential: VoltAxis
    current: Response
  units: {time: ms, potential: mV, current: µA}
  skip_rows: 2
  decimal: ','
  sheet: "Experiment A"
''', encoding="utf-8")
    config = load_config(cfg)
    loaded = read_electrochem_file(path, config.input)
    assert config.input.sheet == "Experiment A"
    assert loaded.report.delimiter == ";"
    assert loaded.report.source_rows == (4, 5)
    assert loaded.data.time_s.tolist() == [0.0, 0.125]
    assert loaded.data.potential_v.tolist() == pytest.approx([0.8205, 0.8225])
    assert loaded.data.current_a.tolist() == pytest.approx([1e-5, 1.35e-5])


def test_decimal_comma_inside_quoted_comma_separated_fields(tmp_path):
    path = tmp_path / "quoted.csv"
    path.write_text('time/s,potential/V,current/A\n"0,0","0,8","0,0001"\n"1,0","0,9","0,0002"\n', encoding="utf-8")
    loaded = read_electrochem_file(path, InputConfig(decimal=","))
    assert loaded.report.delimiter == ","
    assert loaded.data.current_a.tolist() == [0.0001, 0.0002]


def test_workbook_uses_named_sheet_and_preserves_sparse_row_locations(tmp_path):
    path = tmp_path / "Synthetic Data workbook.xlsx"
    workbook = Workbook()
    workbook.active.title = "Notes"
    sheet = workbook.create_sheet("Experiment A")
    sheet.append(["Synthetic Data"])
    sheet.append(["time/s", "potential/V", "current/A", "cycle", ""])
    sheet.append([0.0, 0.8, 1e-5, 7])
    sheet.append([None])
    sheet.append([1.0, 0.9, 2e-5, 7])
    sheet["Z5"].number_format = "0.000"
    workbook.save(path)
    workbook.close()
    loaded = read_electrochem_file(path, InputConfig(sheet="Experiment A", skip_rows=1))
    assert loaded.report.source_rows == (3, 5)
    assert loaded.data.cycle.tolist() == [7, 7]
    with pytest.raises(DataReadError, match="worksheet.*absent") as failure:
        read_electrochem_file(path, InputConfig(sheet="absent"))
    assert failure.value.code == "INVALID_SHEET"


def test_workbook_selection_ignores_chart_sheets_by_index_and_name(tmp_path):
    path = tmp_path / "instrument.xlsx"
    workbook = Workbook()
    data = workbook.active
    data.title = "Acquisition"
    data.append(("time/s", "potential/V", "current/A"))
    data.append((0, .8, 1e-5))
    data.append((1, .9, 2e-5))
    chart = LineChart()
    chart.add_data(Reference(data, min_col=3, min_row=1, max_row=3), titles_from_data=True)
    workbook.create_chartsheet("Preview", index=0).add_chart(chart)
    workbook.save(path)
    workbook.close()

    for selection in (0, "Acquisition"):
        loaded = read_electrochem_file(path, InputConfig(sheet=selection))
        assert loaded.report.sheet == "Acquisition"
        assert loaded.report.source_rows == (2, 3)
        np.testing.assert_allclose(loaded.data.current_a, [1e-5, 2e-5])
    with pytest.raises(DataReadError, match="Preview.*Acquisition") as error:
        read_electrochem_file(path, InputConfig(sheet="Preview"))
    assert error.value.code == "INVALID_SHEET"


def test_configured_alias_resolves_ambiguous_mapping_and_preserves_signal_dimension(tmp_path):
    path = tmp_path / "select.csv"
    path.write_text("time,voltage,current (A),I/mA,current density (mA/cm²)\n0,0.8,0.5,2,4\n1,0.9,0.6,3,5\n", encoding="utf-8")
    with pytest.raises(DataReadError, match="multiple columns match current") as failure:
        read_electrochem_file(path)
    assert failure.value.code == "AMBIGUOUS_COLUMN"
    loaded = read_electrochem_file(path, InputConfig(columns=ColumnMapping(current="I/mA")))
    assert loaded.data.current_a.tolist() == [0.002, 0.003]
    assert any("INPUT_UNITS_DEFAULTED" in item for item in loaded.report.warnings)
    with pytest.raises(DataReadError, match="unsupported unit") as invalid:
        read_electrochem_file(path, InputConfig(columns=ColumnMapping(current="current density (mA/cm²)")))
    assert invalid.value.code == "INVALID_UNIT"


@pytest.mark.parametrize("header, data, code", [
    ("time/s,potential/V,current/A", "0,0.8,inf\n1,0.9,1\n", "INVALID_VALUE"),
    ("time/s,potential/V,current/A", "0,0.8,1,extra\n1,0.9,1\n", "MALFORMED_ROW"),
    ("time/s,potential/V,current/A", "0,0.8,1\n0,0.9,1\n", "INVALID_ACQUISITION"),
    ("time/s,potential/V,current/A,cycle", "0,0.8,1,1.5\n1,0.9,1,2\n", "INVALID_ACQUISITION"),
    ("time/s,potential/V,current/A,cycle", "0,0.8,1,1\n1,0.9,1,2\n2,1.0,1,1\n", "INVALID_ACQUISITION"),
    ("time/s,potential/V,current/A,Ru/ohm", "0,0.8,1,-1\n1,0.9,1,-1\n", "INVALID_METADATA"),
    ("time/s,potential/V,current/A,area/cm²", "0,0.8,1,0.5\n1,0.9,1,0.6\n", "INCONSISTENT_METADATA"),
    ("time,potential,signal", "0,0.8,1\n1,0.9,1\n", "MISSING_COLUMN"),
    ("time,potential,current", "", "EMPTY_FILE"),
    ("time/V,potential/V,current/A", "0,0.8,1\n1,0.9,1\n", "INVALID_UNIT"),
])
def test_file_integrity_errors_are_classified(tmp_path, header, data, code):
    path = tmp_path / "Synthetic Data invalid.csv"
    path.write_text(f"{header}\n{data}", encoding="utf-8")
    with pytest.raises(DataReadError) as failure:
        read_electrochem_file(path)
    assert failure.value.code == code


def test_header_and_config_unit_conflict_fails_before_conversion(tmp_path):
    path = write_synthetic_acquisition(tmp_path / "units.csv", lsv())
    with pytest.raises(DataReadError, match="conflicts with") as failure:
        read_electrochem_file(path, InputConfig(units=InputUnits(potential="V")))
    assert failure.value.code == "UNIT_CONFLICT"


def test_explicit_instrument_headers_still_resolve_unit_suffixes(tmp_path):
    path = tmp_path / "custom.csv"
    path.write_text("clock/ms,VoltAxis_mV,Response/µA\n0,800,2\n250,900,3\n", encoding="utf-8")
    config = InputConfig(columns=ColumnMapping(time="clock/ms", potential="VoltAxis_mV", current="Response/µA"))
    loaded = read_electrochem_file(path, config)
    assert loaded.data.time_s.tolist() == [0, 0.25]
    assert loaded.data.potential_v.tolist() == [0.8, 0.9]
    assert loaded.data.current_a.tolist() == pytest.approx([2e-6, 3e-6])
    with pytest.raises(DataReadError, match="conflicts with"):
        read_electrochem_file(path, replace(config, units=InputUnits(current="mA")))
    path.write_text("time/s,potential/V,通道1/电流\n0,0.8,2\n1,0.9,3\n", encoding="utf-8")
    mapped = InputConfig(columns=ColumnMapping(current="通道1/电流"), units=InputUnits(current="µA"))
    assert read_electrochem_file(path, mapped).data.current_a.tolist() == pytest.approx([2e-6, 3e-6])


def test_metadata_from_file_and_configuration_must_agree(tmp_path):
    path = write_synthetic_acquisition(tmp_path / "metadata.csv", lsv())
    config = AESWConfig(metadata=ExperimentMetadata(electrode_area_cm2=2 * AREA_CM2))
    with pytest.raises(DataReadError, match="electrode_area_cm2") as failure:
        analyze_esw_file(path, config)
    assert failure.value.code == "METADATA_CONFLICT"


def test_adjacent_missing_points_remain_a_data_gap_after_explicit_dropping(tmp_path):
    path = write_synthetic_acquisition(tmp_path / "gap.csv", lsv(), missing_indices=tuple(range(148, 172)))
    config = AESWConfig(input=InputConfig(missing_policy="drop"))
    result = analyze_esw_file(path, config)
    assert result.status == "FAIL"
    assert result.input_report.dropped_source_rows == tuple(range(150, 174))
    assert any("sampling gap" in message for message in result.warnings)


def test_missing_row_fraction_limit_and_malformed_values_are_distinct(tmp_path):
    path = write_synthetic_acquisition(tmp_path / "gap.csv", lsv(), missing_indices=tuple(range(40)))
    with pytest.raises(DataReadError, match="40/651") as limit:
        read_electrochem_file(path, InputConfig(missing_policy="drop"))
    assert limit.value.code == "TOO_MUCH_MISSING_DATA"
    path.write_text("time/s,potential/V,current/A\n0,0.8,bad\n1,0.9,0.0002\n", encoding="utf-8")
    with pytest.raises(DataReadError, match="row 2") as malformed:
        read_electrochem_file(path, InputConfig(missing_policy="drop"))
    assert malformed.value.code == "INVALID_VALUE"


def test_invalid_unit_configuration_is_rejected_when_yaml_is_loaded(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("input:\n  units: {potential: mA}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unit.*for potential"):
        load_config(cfg)


def test_empty_optional_cycle_column_does_not_drop_measurements(tmp_path):
    path = tmp_path / "cycles.csv"
    path.write_text("time/s,potential/V,current/A,cycle\n0,0.8,0.0001,\n1,0.81,0.0002,NA\n", encoding="utf-8")
    loaded = read_electrochem_file(path)
    assert loaded.data.cycle is None
    assert loaded.report.source_rows == (2, 3)
    assert any(warning.startswith("CYCLE_COLUMN_EMPTY") for warning in loaded.report.warnings)
    path.write_text("time/s,potential/V,current/A,cycle\n0,0.8,0.0001,1\n1,0.81,0.0002,\n", encoding="utf-8")
    with pytest.raises(DataReadError, match="row 3 is missing cycle") as error:
        read_electrochem_file(path)
    assert error.value.code == "MISSING_DATA"


@pytest.mark.parametrize("delimiter", [",", "   "])
def test_multiword_headers_parse_units_and_voltage_reference(tmp_path, delimiter):
    path = tmp_path / "annotated.txt"
    header = delimiter.join(("Elapsed time (ms)", "Working electrode potential (mV vs Li/Li+)",
                             "Working electrode current (µA)"))
    rows = [delimiter.join(row) for row in (("0", "800", "2"), ("250", "910", "3"))]
    path.write_text("\n".join([header, *rows]), encoding="utf-8")
    loaded = read_electrochem_file(path)
    assert loaded.report.delimiter == ("," if delimiter == "," else "whitespace")
    assert loaded.report.source_units == {"time": "ms", "potential": "mV", "current": "μA"}
    assert loaded.data.metadata.reference_electrode == "Li/Li+"
    np.testing.assert_allclose(loaded.data.time_s, [0, .25])
    np.testing.assert_allclose(loaded.data.potential_v, [.8, .91])
    np.testing.assert_allclose(loaded.data.current_a, [2e-6, 3e-6])
    assert loaded.report.source_rows == (2, 3)


def test_reference_and_unit_conflicts_are_reported_through_file_api(tmp_path):
    path = tmp_path / "reference.csv"
    path.write_text("time/s,potential (mV vs Li/Li+),current/A,reference electrode\n"
                    "0,800,0.0001,li/Li+\n1,810,0.0002,Li/Li+\n", encoding="utf-8")
    config = AESWConfig(metadata=ExperimentMetadata(reference_electrode="Li/Li+"))
    assert analyze_esw_file(path, config).reference_electrode == "li/Li+"
    config = replace(config, metadata=ExperimentMetadata(reference_electrode="LTO"))
    with pytest.raises(DataReadError, match="reference_electrode") as error:
        analyze_esw_file(path, config)
    assert error.value.code == "METADATA_CONFLICT"
    with pytest.raises(DataReadError, match="configured unit") as error:
        read_electrochem_file(path, InputConfig(units=InputUnits(potential="V")))
    assert error.value.code == "UNIT_CONFLICT"
    path.write_text("time/s,potential (mV vs Li/Li+),current/A,OCP (V vs LTO)\n"
                    "0,800,0.0001,0.8\n1,810,0.0002,0.8\n", encoding="utf-8")
    with pytest.raises(DataReadError, match="ocp header reference") as error:
        read_electrochem_file(path)
    assert error.value.code == "METADATA_CONFLICT"

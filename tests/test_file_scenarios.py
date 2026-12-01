"""Fourteen acceptance scenarios evaluated through real Synthetic Data files."""

from pathlib import Path

import pytest
import yaml

from echem_screening.aesw import Method, Status, analyze_esw_file, load_config
from echem_screening.io import DataReadError
from examples.acceptance import AMBIGUOUS, CURRENT_CONFIG, LOCAL, OVERLAP, acceptance_configs, invalid_input_scenarios, scenarios


@pytest.mark.parametrize("scenario", [pytest.param(item, id=item.key) for item in scenarios()])
def test_synthetic_file_scenarios(tmp_path, scenario):
    path = scenario.write(tmp_path)
    if scenario.missing:
        with pytest.raises(DataReadError, match="row 57") as missing:
            analyze_esw_file(path)
        assert missing.value.code == "MISSING_DATA"
    settings = tmp_path / "acceptance.yaml"
    settings.write_text(yaml.safe_dump(acceptance_configs()[scenario.config_group]), encoding="utf-8")
    result = analyze_esw_file(path, load_config(settings))
    branch = result.cycles[0].branches[0]
    assert result.status is scenario.status
    assert result.input_report.rows_retained == len(scenario.data.time_s) - len(scenario.missing)
    assert tuple(event.classification for event in branch.events) == scenario.classes
    assert result.reference_electrode == scenario.data.metadata.reference_electrode
    resolved = [peak.potential_v for event in branch.events if event.classification in {LOCAL, OVERLAP} for peak in event.peaks]
    assert resolved == pytest.approx(scenario.peak_v, abs=scenario.tolerance_v)
    if scenario.wall_v is None:
        assert branch.sustained.potential_v is None
        assert result.ESW_sustained is None
    else:
        assert branch.sustained.potential_v == pytest.approx(scenario.wall_v, abs=scenario.tolerance_v)
        assert branch.sustained.potential_v == branch.sustained_method_results[Method.THRESHOLD].potential_v
    if scenario.classes == (OVERLAP,):
        assert branch.sustained.candidate_v is not None
        assert branch.sustained.confidence_score.score < 80
    elif scenario.classes == (AMBIGUOUS,):
        assert branch.sustained.candidate_v is not None
        assert branch.sustained.limit is None
    elif not scenario.classes:
        limit = branch.sustained.limit
        assert limit.operator == "<" and limit.potential_v == pytest.approx(scenario.data.potential_v[-1])

    if scenario.key.startswith("09"):
        assert branch.prepared.resampled
    if scenario.key.startswith("10"):
        ox = result.cycle_comparisons[0].directions[0]
        assert "FIRST_CYCLE_PEAK_DECAY" in ox.behaviors
        assert ox.peak_changes[0].signal_magnitude_ratio == pytest.approx(0.28 / 0.72, rel=0.005)
        assert ox.sustained_onset_change_v == pytest.approx(0.080, abs=0.001)
        assert result.ESW_first == pytest.approx(0.0900654, abs=0.001)
        assert result.ESW_sustained == pytest.approx(0.4327778, abs=0.001)
    if scenario.missing:
        assert result.input_report.dropped_source_rows == (57, 277)
        assert any("MISSING_ROWS_DROPPED" in warning for warning in result.warnings)


def test_14_illegal_unit_and_missing_area_after_file_ingestion(tmp_path):
    invalid, without_area = (case.write(tmp_path) for case in invalid_input_scenarios())
    with pytest.raises(DataReadError, match="unsupported unit.*current") as failure:
        analyze_esw_file(invalid)
    assert failure.value.code == "INVALID_UNIT"

    result = analyze_esw_file(without_area)
    assert result.status is Status.FAIL
    assert result.E_ox_first is result.E_ox_sustained is None
    assert any("ELECTRODE_AREA_REQUIRED" in warning for warning in result.warnings)
    current = analyze_esw_file(without_area, CURRENT_CONFIG)
    assert current.signal_unit == "A"
    assert current.charge_unit == "C"
    assert current.status is Status.PASS
    assert current.E_ox_sustained == pytest.approx(1.585, abs=0.001)
    assert any("CURRENT_MODE" in warning for warning in current.warnings)


def test_published_acceptance_dataset_matches_manifest():
    root = Path(__file__).resolve().parents[1] / "examples" / "acceptance_data"
    document = yaml.safe_load((root / "configs" / "manifest.yaml").read_text(encoding="utf-8"))
    cases = document["cases"]
    assert document["dataset_kind"] == "Synthetic Data"
    assert {row["category"] for row in cases} == {f"{i:02d}" for i in range(1, 15)}
    assert len({row["file"] for row in cases}) == 18
    for row in cases:
        config = load_config(root / row["config"])
        if row["error"] is not None:
            with pytest.raises(DataReadError) as error:
                analyze_esw_file(root / row["file"], config)
            assert error.value.code == row["error"]
            continue
        result = analyze_esw_file(root / row["file"], config)
        branch = result.cycles[0].branches[0]
        assert result.status.value == row["status"], row["case"]
        assert [event.classification.value for event in branch.events] == row["report_first_branch_events"]
        assert list(result.input_report.dropped_source_rows) == row["dropped_source_rows"]
        if row["sustained_truth_v"] is None:
            assert branch.sustained.potential_v is None
        else:
            assert branch.sustained.potential_v == pytest.approx(row["sustained_truth_v"], abs=row["tolerance_v"])
        if row["sustained_limit"] is not None:
            assert branch.sustained.limit.operator == row["sustained_limit"]["operator"]
            assert branch.sustained.limit.potential_v == pytest.approx(row["sustained_limit"]["potential_v"])
        if row["peak_truth_v"]:
            peaks = [peak.potential_v for event in branch.events if event.classification in {LOCAL, OVERLAP} for peak in event.peaks]
            assert peaks == pytest.approx(row["peak_truth_v"], abs=row["tolerance_v"])

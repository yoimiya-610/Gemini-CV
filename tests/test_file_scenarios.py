"""Fourteen acceptance scenarios evaluated through real Synthetic Data files."""

from dataclasses import dataclass, replace

import numpy as np
import pytest

from echem_screening.aesw import AESWConfig, Method, ReactionClass, Status, analyze_esw_file
from echem_screening.aesw.config import PreprocessConfig, ThresholdConfig
from echem_screening.io import DataReadError, ElectrochemData, InputConfig
from echem_screening.preprocess import ScanDirection

from .synthetic import AREA_CM2, PEAK_CENTER_V, cv, gaussian, lsv, wall
from .synthetic_files import write_synthetic_acquisition

_LOCAL = ReactionClass.LOCAL_PEAK
_WALL = ReactionClass.SUSTAINED_REACTION
_OVERLAP = ReactionClass.OVERLAPPED
_UNKNOWN = ReactionClass.AMBIGUOUS
_RED = ScanDirection.REDUCTION


@dataclass(frozen=True)
class Scenario:
    key: str
    data: ElectrochemData
    classes: tuple[ReactionClass, ...]
    wall_v: float | None
    status: Status = Status.PASS
    tolerance_v: float = 0.001
    peak_v: tuple[float, ...] = ()
    config: AESWConfig = AESWConfig()
    missing: tuple[int, ...] = ()


def _scenarios() -> tuple[Scenario, ...]:
    return (
        Scenario("01_standard_wall", lsv(), (_WALL,), 1.585),
        Scenario("02_local_oxidation", lsv(lambda x: gaussian(x) + wall(x)), (_LOCAL, _WALL), 1.585,
                 peak_v=(0.8 + PEAK_CENTER_V,)),
        Scenario("03_local_reduction", lsv(lambda x: gaussian(x) + wall(x), direction=_RED), (_LOCAL, _WALL), 0.015,
                 peak_v=(0.8 - PEAK_CENTER_V,)),
        Scenario("04_multiple_peaks", lsv(lambda x: gaussian(x, center=0.29, sigma=0.018)
                                          + gaussian(x, center=0.53, sigma=0.021) + wall(x)),
                 (_LOCAL, _LOCAL, _WALL), 1.585, peak_v=(1.09, 1.33)),
        Scenario("05_peak_wall_overlap", lsv(lambda x: wall(x, start=0.69, slope=9) +
                                             gaussian(x, center=0.7967, sigma=0.019, height=0.22)),
                 (_OVERLAP,), None, Status.REVIEW, 0.006, peak_v=(1.5967,)),
        *(
            Scenario(f"06_noise_{level}", lsv(noise=level, drift_per_v=0.13), (_WALL,), 1.585,
                     tolerance_v=0.004, config=AESWConfig(preprocess=PreprocessConfig(oxidation_stable_range_v=(0.83, 1.28))))
            for level in (0.002, 0.007, 0.010)
        ),
        Scenario("07_background_drift", lsv(baseline=-0.13, drift_per_v=0.41), (_WALL,), 1.585),
        *(
            Scenario(f"08_current_scale_{scale}", lsv(lambda x, s=scale: s * wall(x), baseline=scale * 0.02,
                                                       drift_per_v=scale * 0.055, area_cm2=2.7),
                     (_WALL,), 1.585, config=AESWConfig(threshold=ThresholdConfig(density_threshold_ma_cm2=scale * 0.1)))
            for scale in (1e-3, 1e2)
        ),
        Scenario("09_irregular_sampling", lsv(irregular=True), (_WALL,), 1.585),
        Scenario("10_multi_cycle_decay", cv(peak_centers=(0.68, 0.69)), (_LOCAL, _WALL), 1.275, peak_v=(0.98,)),
        Scenario("11_insufficient_scan", lsv(lambda x: wall(x, start=1.255, slope=10.0)), (_UNKNOWN,), None, Status.REVIEW),
        Scenario("12_missing_rows", lsv(), (_WALL,), 1.585, config=AESWConfig(input=InputConfig(missing_policy="drop")), missing=(55, 275)),
        Scenario("13_no_boundary", lsv(np.zeros_like, direction=_RED), (), None, Status.OUT_OF_RANGE),
    )


@pytest.mark.parametrize("scenario", [pytest.param(item, id=item.key) for item in _scenarios()])
def test_synthetic_file_scenarios(tmp_path, scenario):
    suffix = (".csv", ".txt", ".xlsx")[(int(scenario.key[:2]) - 1) % 3]
    path = write_synthetic_acquisition(tmp_path / f"Synthetic_Data_{scenario.key}{suffix}", scenario.data,
                                       missing_indices=scenario.missing)
    if scenario.missing:
        with pytest.raises(DataReadError, match="row 57") as missing:
            analyze_esw_file(path)
        assert missing.value.code == "MISSING_DATA"
    result = analyze_esw_file(path, scenario.config)
    branch = result.cycles[0].branches[0]
    assert result.status is scenario.status
    assert result.input_report.rows_retained == len(scenario.data.time_s) - len(scenario.missing)
    assert tuple(event.classification for event in branch.events) == scenario.classes
    assert result.reference_electrode == scenario.data.metadata.reference_electrode
    resolved = [peak.potential_v for event in branch.events if event.classification in {_LOCAL, _OVERLAP} for peak in event.peaks]
    assert resolved == pytest.approx(scenario.peak_v, abs=scenario.tolerance_v)
    if scenario.wall_v is None:
        assert branch.sustained.potential_v is None
        assert result.ESW_sustained is None
    else:
        assert branch.sustained.potential_v == pytest.approx(scenario.wall_v, abs=scenario.tolerance_v)
        assert branch.sustained.potential_v == branch.sustained_method_results[Method.THRESHOLD].potential_v
    if scenario.classes == (_OVERLAP,):
        assert branch.sustained.candidate_v is not None
        assert branch.sustained.confidence_score.score < 80
    elif scenario.classes == (_UNKNOWN,):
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
    invalid = write_synthetic_acquisition(tmp_path / "Synthetic_Data_14_invalid_unit.csv", lsv(), current_unit="mA/cm²")
    with pytest.raises(DataReadError, match="unsupported unit.*current") as failure:
        analyze_esw_file(invalid)
    assert failure.value.code == "INVALID_UNIT"

    without_area = write_synthetic_acquisition(tmp_path / "Synthetic_Data_14_no_electrode_area.xlsx", lsv(area_cm2=None))
    result = analyze_esw_file(without_area)
    assert result.status is Status.FAIL
    assert result.E_ox_first is result.E_ox_sustained is None
    assert any("ELECTRODE_AREA_REQUIRED" in warning for warning in result.warnings)
    current_config = replace(AESWConfig(), mode="current", threshold=ThresholdConfig(current_threshold_a=0.1 * AREA_CM2 / 1_000))
    current = analyze_esw_file(without_area, current_config)
    assert current.signal_unit == "A"
    assert current.charge_unit == "C"
    assert current.status is Status.PASS
    assert current.E_ox_sustained == pytest.approx(1.585, abs=0.001)
    assert any("CURRENT_MODE" in warning for warning in current.warnings)

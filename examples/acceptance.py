"""Generate the 14-category Synthetic Data acceptance dataset and its expected outcomes."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from echem_screening.aesw import AESWConfig, ReactionClass, Status
from echem_screening.aesw.config import ThresholdConfig
from echem_screening.io import ElectrochemData
from echem_screening.preprocess import ScanDirection

from .synthetic_files import write_synthetic_acquisition
from .synthetic_signals import AREA_CM2, PEAK_CENTER_V, cv, gaussian, lsv, wall

LOCAL = ReactionClass.LOCAL_PEAK
WALL = ReactionClass.SUSTAINED_REACTION
OVERLAP = ReactionClass.OVERLAPPED
AMBIGUOUS = ReactionClass.AMBIGUOUS
REDUCTION = ScanDirection.REDUCTION
CURRENT_CONFIG = AESWConfig(mode="current", threshold=ThresholdConfig(current_threshold_a=0.1 * AREA_CM2 / 1_000))
_CATEGORY14_FORMATS = {"14_invalid_unit": ".csv", "14_no_electrode_area": ".xlsx"}


def acceptance_configs() -> dict[str, dict]:
    """Overrides used only by the Synthetic Data cases listed in the manifest."""
    return {
        "default": {},
        "noise": {"preprocess": {"oxidation_stable_range_v": [0.83, 1.28]}},
        "small_current": {"threshold": {"density_threshold_ma_cm2": 1e-4}},
        "large_current": {"threshold": {"density_threshold_ma_cm2": 10.0}},
        "drop_missing": {"input": {"missing_policy": "drop"}},
        "current_mode": {"mode": "current", "threshold": {"current_threshold_a": CURRENT_CONFIG.absolute_threshold}},
    }


@dataclass(frozen=True)
class Scenario:
    key: str
    data: ElectrochemData
    classes: tuple[ReactionClass, ...]
    wall_v: float | None
    status: Status = Status.PASS
    tolerance_v: float = 0.001
    peak_v: tuple[float, ...] = ()
    config_group: str = "default"
    missing: tuple[int, ...] = ()
    current_header_unit: str = "µA"
    input_error: str | None = None

    @property
    def filename(self) -> str:
        suffix = (".csv", ".txt", ".xlsx")[(int(self.key[:2]) - 1) % 3]
        return f"Synthetic_Data_{self.key}{_CATEGORY14_FORMATS.get(self.key, suffix)}"

    def write(self, directory: Path) -> Path:
        return write_synthetic_acquisition(directory / self.filename, self.data, missing_indices=self.missing,
                                           current_unit=self.current_header_unit)


def scenarios() -> tuple[Scenario, ...]:
    """Return synthetic curves and references for the report-cycle first branch."""
    return (
        Scenario("01_standard_wall", lsv(), (WALL,), 1.585),
        Scenario("02_local_oxidation", lsv(lambda x: gaussian(x) + wall(x)), (LOCAL, WALL), 1.585,
                 peak_v=(0.8 + PEAK_CENTER_V,)),
        Scenario("03_local_reduction", lsv(lambda x: gaussian(x) + wall(x), direction=REDUCTION), (LOCAL, WALL), 0.015,
                 peak_v=(0.8 - PEAK_CENTER_V,)),
        Scenario("04_multiple_peaks", lsv(lambda x: gaussian(x, center=0.29, sigma=0.018)
                                         + gaussian(x, center=0.53, sigma=0.021) + wall(x)),
                 (LOCAL, LOCAL, WALL), 1.585, peak_v=(1.09, 1.33)),
        Scenario("05_peak_wall_overlap", lsv(lambda x: wall(x, start=0.69, slope=9) +
                                             gaussian(x, center=0.7967, sigma=0.019, height=0.22)),
                 (OVERLAP,), None, Status.REVIEW, 0.006, peak_v=(1.5967,)),
        *(Scenario(f"06_noise_{level}", lsv(noise=level, drift_per_v=0.13), (WALL,), 1.585,
                   tolerance_v=0.004, config_group="noise") for level in (0.002, 0.007, 0.010)),
        Scenario("07_background_drift", lsv(baseline=-0.13, drift_per_v=0.41), (WALL,), 1.585),
        *(Scenario(f"08_current_scale_{scale}", lsv(lambda x, s=scale: s * wall(x), baseline=scale * 0.02,
                                                    drift_per_v=scale * 0.055, area_cm2=2.7),
                   (WALL,), 1.585, config_group=config) for scale, config in ((1e-3, "small_current"), (1e2, "large_current"))),
        Scenario("09_irregular_sampling", lsv(irregular=True), (WALL,), 1.585),
        Scenario("10_multi_cycle_decay", cv(peak_centers=(0.68, 0.69)), (LOCAL, WALL), 1.275, peak_v=(0.98,)),
        Scenario("11_insufficient_scan", lsv(lambda x: wall(x, start=1.255, slope=10.0)), (AMBIGUOUS,), None, Status.REVIEW),
        Scenario("12_missing_rows", lsv(), (WALL,), 1.585, config_group="drop_missing", missing=(55, 275)),
        Scenario("13_no_boundary", lsv(np.zeros_like, direction=REDUCTION), (), None, Status.OUT_OF_RANGE),
    )


def invalid_input_scenarios() -> tuple[Scenario, Scenario]:
    return (
        Scenario("14_invalid_unit", lsv(), (), None, Status.FAIL, current_header_unit="mA/cm²", input_error="INVALID_UNIT"),
        Scenario("14_no_electrode_area", lsv(area_cm2=None), (), None, Status.FAIL),
    )


def generate_acceptance_dataset(directory: str | Path) -> Path:
    """Write the data, case-specific YAML overrides, and a manifest of expected results."""
    root = Path(directory)
    configurations = root / "configs"
    configurations.mkdir(parents=True, exist_ok=True)
    for name, parameters in acceptance_configs().items():
        (configurations / f"{name}.yaml").write_text(yaml.safe_dump(parameters, allow_unicode=True), encoding="utf-8")
    cases = (*scenarios(), *invalid_input_scenarios())
    rows = []
    for case in cases:
        rows.append({
            "dataset_kind": "Synthetic Data", "category": case.key[:2], "case": case.key,
            "file": case.write(root).name, "config": f"configs/{case.config_group}.yaml",
            "status": case.status.value, "error": case.input_error,
            "report_first_branch_events": [event.value for event in case.classes],
            "sustained_truth_v": case.wall_v, "peak_truth_v": list(case.peak_v),
            "tolerance_v": case.tolerance_v, "dropped_source_rows": [index + 2 for index in case.missing],
            "sustained_limit": {"operator": "<", "potential_v": float(case.data.potential_v[-1])}
            if case.status is Status.OUT_OF_RANGE else None,
        })
    rows.append(dict(rows[-1], case="14_current_mode", config="configs/current_mode.yaml", status=Status.PASS.value,
                     report_first_branch_events=[WALL.value], sustained_truth_v=1.585))
    manifest = configurations / "manifest.yaml"
    manifest.write_text(yaml.safe_dump({"dataset_kind": "Synthetic Data", "cases": rows}, sort_keys=False, allow_unicode=True),
                        encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = generate_acceptance_dataset(args.output)
    print(f"Wrote Synthetic Data acceptance cases and manifest to {manifest}")


if __name__ == "__main__":
    main()

"""Generate the AESW demonstration dataset and optionally render its reports."""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from echem_screening.aesw import AESWConfig, PlotConfig, analyze_esw_file, export_esw_result, load_config, run_esw_batch
from echem_screening.preprocess import ScanDirection

from .synthetic_files import write_synthetic_acquisition
from .synthetic_signals import cv, gaussian, lsv, wall


def generate_dataset(directory: str | Path) -> tuple[Path, ...]:
    """Write a three-file demonstration and return paths in sample order."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    peak_on_wall = lsv(lambda x: wall(x, start=0.69, slope=9.0) + gaussian(x, center=0.7967, sigma=0.019, height=0.22))
    acquisitions = (
        ("01_Synthetic_Data_CV.csv", cv(peak_centers=(0.68, 0.69))),
        ("02_Synthetic_Data_OVERLAPPED.txt", peak_on_wall),
        ("03_Synthetic_Data_OUT_OF_RANGE.xlsx", lsv(np.zeros_like, direction=ScanDirection.REDUCTION, stop_v=1.0)),
    )
    return tuple(write_synthetic_acquisition(root / name, data) for name, data in acquisitions)


def publish_example_reports(data_directory: Path, results_directory: Path, config: AESWConfig) -> None:
    """Publish relocatable reports for the simulations distributed with this repository."""
    batch = results_directory / "batch"
    research = results_directory / "research"
    if (batch / "summary.json").exists() or (research / "report.json").exists():
        raise ValueError("select an unused directory for the published example report")
    overview = replace(config, plotting=replace(config.plotting, enabled=True, export_individual_plots=False, formats=("png",)))
    outcome = run_esw_batch(data_directory, overview, batch, "json")
    if outcome.failed_count:
        raise ValueError("a synthetic input failed while preparing the example reports")
    index = json.loads((batch / "summary.json").read_text(encoding="utf-8"))
    cv_sample = next(sample for sample in index["samples"] if sample["sample"] == "01_Synthetic_Data_CV.csv")
    config = replace(config, plotting=PlotConfig(export_individual_plots=True, formats=("png", "svg", "pdf")))
    export_esw_result(analyze_esw_file(cv_sample["source_path"], config), research, "json")

    # 示例输入随仓库分发。使用相对于数据集根目录的路径，便于在其他机器上核对来源。
    data_name = data_directory.name
    for path in (batch / "summary.json", *batch.glob("samples/*/report.json"), research / "report.json"):
        contents = json.loads(path.read_text(encoding="utf-8"))
        for row in [contents, *contents.get("samples", []), contents.get("input_report") or {}]:
            if row.get("source_path") is not None:
                row["source_path"] = f"{data_name}/{Path(row['source_path']).name}"
            if "directory" in row:
                row["directory"] = data_name
        path.write_text(json.dumps(contents, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = json.loads((batch / "summary.json").read_text(encoding="utf-8"))
    fields = ("sample", "status", "confidence_score", "reference_electrode", "E_red_first", "E_ox_first", "ESW_first",
              "E_red_sustained", "E_ox_sustained", "ESW_sustained", "E_red_sustained_limit_operator", "E_red_sustained_limit_v",
              "E_ox_sustained_candidate_v", "report_directory")
    with (batch / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary["samples"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("examples/data"))
    parser.add_argument("--config", type=Path, help="YAML configuration for the example analysis")
    parser.add_argument("--report-dir", type=Path, help="write a batch summary and one diagnostic overview per sample")
    parser.add_argument("--research-dir", type=Path, help="also export the CV research figures in PNG, SVG, and PDF")
    parser.add_argument("--published-dir", type=Path, help="write the relocatable layout distributed in examples/results")
    args = parser.parse_args()
    paths = generate_dataset(args.data_dir)
    print(f"Wrote {len(paths)} Synthetic Data acquisitions to {args.data_dir}")
    config = load_config(args.config) if args.config is not None else AESWConfig()
    if args.report_dir is not None:
        batch = run_esw_batch(args.data_dir, config, args.report_dir)
        print(f"Wrote reports for {batch.file_count} samples to {args.report_dir}")
        if batch.failed_count:
            raise SystemExit(1)
    if args.research_dir is not None:
        research = replace(config, plotting=PlotConfig(export_individual_plots=True, formats=("png", "svg", "pdf")))
        files = export_esw_result(analyze_esw_file(paths[0], research), args.research_dir, "json")
        print(f"Wrote {len(files) - 1} figure files and the sample JSON report to {args.research_dir}")
    if args.published_dir is not None:
        publish_example_reports(args.data_dir, args.published_dir, config)
        print(f"Wrote published example reports to {args.published_dir}")


if __name__ == "__main__":
    main()

"""Console entry point for Fc/Fc⁺ internal-standard analysis."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from yaml import YAMLError

from ..io._paths import check_output_path
from .analysis import analyze_fc_peaks
from .config import FcConfig, load_fc_config
from .export import default_config_yaml, report_text, write_fc_report
from .figures import export_fc_plots
from .manifest import load_dataset, load_manifest, shared_metadata
from .models import FcStatus


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fcstd", description="Attribute Fc/Fc⁺ peaks and extract a referenced midpoint.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    analyze = commands.add_parser("analyze", help="analyse the acquisitions named by one manifest")
    analyze.add_argument("manifest", type=Path, help="YAML manifest describing one formulation")
    analyze.add_argument("-c", "--config", type=Path, help="YAML analysis configuration")
    analyze.add_argument("-o", "--output", type=Path,
                         help="report path, or - for standard output (default: <manifest>.fc.json)")
    analyze.add_argument("--figures", action="store_true",
                         help="also write the diagnostic figure next to the report")
    analyze.add_argument("--figure-dir", type=Path, help="figure directory (default: the report directory)")
    template = commands.add_parser("config", help="write the complete default configuration")
    template.add_argument("-o", "--output", type=Path, help="destination path, or - for standard output")
    return parser


def _render_default_config(output: Path | None) -> int:
    text = default_config_yaml()
    if output is None or str(output) == "-":
        sys.stdout.write(text)
        return 0
    check_output_path(output, set())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(f"Wrote default configuration to {output}")
    return 0


def _summary(result, report: Path | None) -> str:
    level = int(result.evidence_level)
    score = "n/a" if result.confidence_score is None else f"{result.confidence_score:.2f}"
    midpoint = "n/a" if result.e_mid_candidate_v is None else f"{result.e_mid_candidate_v * 1e3:+.2f} mV"
    target = result.reference_electrode or "unreferenced"
    action = "none" if result.recommended_action is None else result.recommended_action.action
    where = "" if report is None else f" Report: {report}"
    return (
        f"{result.formulation_id}: {result.status.value} "
        f"(level {level}, score {score}, E_mid {midpoint} vs {target}, next {action}).{where}"
    )


def _analyze(args: argparse.Namespace) -> int:
    config = load_fc_config(args.config) if args.config is not None else FcConfig()
    manifest = load_manifest(args.manifest)
    dataset, reports = load_dataset(manifest, config)
    # Reject an inconsistent reference before any number is computed, so a
    # partially valid result is never produced for a mixed dataset.
    shared_metadata(dataset, config)
    result = replace(analyze_fc_peaks(dataset, config), input_reports=reports)

    protected = {manifest.path.resolve()}
    if args.config is not None:
        protected.add(args.config.resolve())
    protected.update(entry.path for entry in manifest.traces)

    if args.output is not None and str(args.output) == "-":
        sys.stdout.write(report_text(result, reports) + "\n")
        destination = None
    else:
        destination = args.output
        if destination is None:
            destination = manifest.path.with_name(f"{manifest.path.stem}.fc.json")
        write_fc_report(result, destination, protected=protected, inputs=reports)

    if args.figures or args.figure_dir is not None:
        figure_directory = args.figure_dir if args.figure_dir is not None else (
            Path.cwd() if destination is None else destination.parent
        )
        written = export_fc_plots(result, figure_directory, formats=config.plotting.formats)
        for path in written:
            print(f"Figure: {path}", file=sys.stderr if destination is None else sys.stdout)
    print(_summary(result, destination), file=sys.stderr if destination is None else sys.stdout)
    return 1 if result.status is FcStatus.DATA_ERROR else 0


def main(argv: list[str] | None = None) -> int:
    """Return 0 for a completed run, 1 for a data error, or 2 for a setup error."""
    args = _parser().parse_args(argv)
    _make_console_safe()
    try:
        if args.command == "config":
            return _render_default_config(args.output)
        return _analyze(args)
    except (OSError, RuntimeError, ValueError, YAMLError) as error:
        # DataReadError, FcManifestError and MetadataConflictError all derive
        # from ValueError, so the setup failures share one exit code.
        code = getattr(error, "code", "FC_ERROR")
        print(f"{code}: {error}", file=sys.stderr)
        return 2


def _make_console_safe() -> None:
    """Keep a diagnostic message from becoming a traceback on a legacy console.

    Several messages contain typographic characters that a cp936 or cp1252
    terminal cannot encode. Replacing those characters keeps the exit code and
    the rest of the message intact.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="replace")
        except (ValueError, OSError):
            continue

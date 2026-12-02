"""Console entry point for file analysis and batch reports."""

import argparse
import logging
import sys
from pathlib import Path

from yaml import YAMLError

from ..io import DataReadError
from .batch import BatchItem, FileError, analyze_esw_file
from .config import AESWConfig, load_config
from .export import ExportFormat, _export_error, _formats, export_esw_result, run_esw_batch
from .models import Status


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aesw", description="Analyze apparent electrochemical stability windows.")
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("file", help="analyze one CSV, TXT, or XLSX acquisition")
    batch = commands.add_parser("batch", help="analyze supported files in a directory")
    single.add_argument("path", type=Path, help="acquisition file")
    batch.add_argument("path", type=Path, help="directory containing acquisition files")
    for command in (single, batch):
        command.add_argument("-c", "--config", type=Path, help="YAML analysis configuration")
        command.add_argument("-o", "--output", type=Path, help="report directory")
        command.add_argument("--format", choices=[item.value for item in ExportFormat], action="append", dest="formats",
                             help="report format, repeatable (default: json, csv, xlsx)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Return 0 for a completed run, 1 for per-file failures, or 2 for a setup error."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    try:
        config = load_config(args.config) if args.config is not None else AESWConfig()
        protected = set() if args.config is None else {args.config.resolve()}
        formats = _formats(args.formats or tuple(ExportFormat))
        if args.command == "file":
            output = args.output if args.output is not None else args.path.with_name(f"{args.path.name}.aesw")
            return _file(args.path, config, output, formats, protected)
        output = args.output if args.output is not None else args.path / "aesw_results"
        report = run_esw_batch(args.path, config, output, formats, protected_paths=protected)
        print(f"Processed {report.file_count} file(s), {report.failed_count} failed, {report.error_count} file or export error(s). Reports: {output}")
        return int(report.failed_count > 0)
    except (OSError, RuntimeError, ValueError, YAMLError) as error:
        code = error.code if isinstance(error, DataReadError) else "AESW_ERROR"
        print(f"{code}: {error}", file=sys.stderr)
        return 2


def _file(path: Path, config: AESWConfig, output: Path, formats: tuple[ExportFormat, ...], protected: set[Path]) -> int:
    try:
        result = analyze_esw_file(path, config)
    except DataReadError as error:
        item = BatchItem(path, error=FileError(error.code, type(error).__name__, str(error)))
        _export_error(item, output, formats, config, protected)
        print(f"{path}: [{error.code}] {error}. Report: {output}", file=sys.stderr)
        return 1
    export_esw_result(result, output, formats, protected_paths=protected)
    print(f"{path}: {result.status.value}. Reports: {output}")
    if result.status is Status.FAIL:
        print(result.recommended_action, file=sys.stderr)
    return int(result.status is Status.FAIL)


if __name__ == "__main__":
    raise SystemExit(main())

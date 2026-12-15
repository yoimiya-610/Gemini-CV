"""HTS pipeline batch CLI: run, review, export.

Subcommands:
  run-batch    Run the pipeline on a manifest and export results.
  apply-review Merge reviewer decisions back into results.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .bundle import load_bundles
from .export import export_batch
from .pipeline import run_hts_formulation
from .review import apply_review_decisions, write_review_queue


def _run_batch(args: argparse.Namespace) -> int:
    loaded = load_bundles(args.manifest)
    if loaded.errors:
        for error in loaded.errors:
            print(f"error: {error.code}: {error.message}", file=sys.stderr)
        return 1
    results = tuple(run_hts_formulation(bundle) for bundle in loaded.bundles)
    if args.review_queue:
        write_review_queue(results, Path(args.review_queue))
    if args.export:
        export_batch(results, Path(args.export), args.format)
    return 0


def _apply_review(args: argparse.Namespace) -> int:
    # Re-run the pipeline to get fresh results, then apply decisions.
    loaded = load_bundles(args.manifest)
    if loaded.errors:
        for error in loaded.errors:
            print(f"error: {error.code}: {error.message}", file=sys.stderr)
        return 1
    results = tuple(run_hts_formulation(bundle) for bundle in loaded.bundles)
    updated = apply_review_decisions(results, Path(args.decisions))
    if args.export:
        export_batch(updated, Path(args.export), args.format)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hts", description="HTS pipeline batch runner")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run-batch", help="Run the pipeline on a manifest")
    run.add_argument("manifest", type=Path, help="Path to manifest CSV/JSON/YAML")
    run.add_argument("--export", type=Path, help="Export results to this path")
    run.add_argument("--format", default="csv", choices=["csv", "json", "parquet", "xlsx"])
    run.add_argument("--review-queue", type=Path, help="Write review queue to this path")
    run.set_defaults(func=_run_batch)

    review = sub.add_parser("apply-review", help="Apply reviewer decisions")
    review.add_argument("manifest", type=Path, help="Path to manifest CSV/JSON/YAML")
    review.add_argument("--decisions", type=Path, required=True, help="Path to decisions JSON")
    review.add_argument("--export", type=Path, help="Export results to this path")
    review.add_argument("--format", default="csv", choices=["csv", "json", "parquet", "xlsx"])
    review.set_defaults(func=_apply_review)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

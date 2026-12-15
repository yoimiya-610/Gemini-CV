"""HTS pipeline stage-three tests: figures and regression."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

from pathlib import Path

import pytest

from echem_screening.hts_pipeline import load_bundles, run_hts_formulation
from echem_screening.hts_pipeline.figures import (
    confidence_scatter, export_batch_figures, routing_distribution, window_panorama,
)

from .hts_helpers import make_bundle


def test_routing_distribution_generates_png(tmp_path: Path):
    manifest = make_bundle(tmp_path / "fig")
    loaded = load_bundles(manifest)
    results = tuple(run_hts_formulation(b) for b in loaded.bundles)
    written = routing_distribution(results, tmp_path / "out", ("png",))
    assert len(written) == 1
    assert written[0].suffix == ".png"
    assert written[0].stat().st_size > 0


def test_window_panorama_generates_png(tmp_path: Path):
    manifest = make_bundle(tmp_path / "fig")
    loaded = load_bundles(manifest)
    results = tuple(run_hts_formulation(b) for b in loaded.bundles)
    written = window_panorama(results, tmp_path / "out", ("png",))
    assert len(written) == 1
    assert written[0].stat().st_size > 0


def test_confidence_scatter_generates_png(tmp_path: Path):
    manifest = make_bundle(tmp_path / "fig")
    loaded = load_bundles(manifest)
    results = tuple(run_hts_formulation(b) for b in loaded.bundles)
    written = confidence_scatter(results, tmp_path / "out", ("png",))
    # May be empty if fc_confidence is None, but should not raise
    assert isinstance(written, list)


def test_export_batch_figures_all_three(tmp_path: Path):
    manifest = make_bundle(tmp_path / "fig")
    loaded = load_bundles(manifest)
    results = tuple(run_hts_formulation(b) for b in loaded.bundles)
    written = export_batch_figures(results, tmp_path / "out", ("png",))
    names = {p.name for p in written}
    assert "routing_distribution.png" in names
    assert "window_panorama.png" in names


def test_figures_empty_results_returns_empty(tmp_path: Path):
    for func in (routing_distribution, window_panorama, confidence_scatter, export_batch_figures):
        written = func((), tmp_path / f"empty_{func.__name__}", ("png",))
        assert written == []

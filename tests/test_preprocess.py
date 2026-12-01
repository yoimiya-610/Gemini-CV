from dataclasses import replace

import numpy as np
import pytest

from echem_screening.aesw import AESWConfig, analyze_esw, prepare_branch
from echem_screening.aesw.config import PreprocessConfig
from echem_screening.aesw.preprocess import BranchPreparationError
from echem_screening.io import ElectrochemData
from echem_screening.plotting import publication_style
from echem_screening.preprocess import ScanDirection, split_scan_branches
from echem_screening.preprocess.signals import mad_sigma

from .synthetic import cv, lsv


@pytest.mark.parametrize("explicit, labels", [(True, [7, 7, 9, 9]), (False, [1, 1, 2, 2])])
def test_cv_split_preserves_vertices_direction_and_acquisition_order(explicit, labels):
    data = cv(explicit=explicit)
    branches = split_scan_branches(data)
    assert [item.cycle for item in branches] == labels
    assert [item.direction for item in branches] == [ScanDirection.OXIDATION, ScanDirection.REDUCTION] * 2
    assert [item.index_in_cycle for item in branches] == [0, 1, 0, 1]
    assert [item.cycle_inferred for item in branches] == [not explicit] * 4
    assert branches[0].raw_indices[-1] == branches[1].raw_indices[0]
    assert branches[0].potential_v[-1] == pytest.approx(1.9)
    for item in branches:
        assert np.all(np.diff(item.time_s) > 0)
        assert np.all(item.direction.sign * np.diff(item.potential_v) > 0)
        np.testing.assert_array_equal(item.current_a, data.current_a[item.raw_indices])


def test_minor_potential_backtracking_and_holds_are_retained_for_integration():
    data = lsv()
    revised = data.potential_v.copy()
    revised[150] = revised[149]
    revised[250] = revised[249] - 0.002
    data = replace(data, potential_v=revised)
    (raw,) = split_scan_branches(data)
    branch = prepare_branch(raw, data.metadata, AESWConfig())
    assert len(branch.raw.time_s) == len(data.time_s)
    assert not np.any(np.isin(branch.advancing_indices, [150, 250]))
    assert branch.discarded_fraction == pytest.approx(2 / len(data.time_s))
    assert any("NONADVANCING_POTENTIAL" in warning for warning in branch.warnings)


@pytest.mark.parametrize("step", [0.001, 0.002, 0.004])
def test_sg_window_uses_potential_width(step):
    data = lsv(step_v=step)
    branch = prepare_branch(split_scan_branches(data)[0], data.metadata, AESWConfig())
    assert branch.smoothing_points % 2 == 1
    assert 0.020 - 2 * step - 1e-12 <= branch.smoothing_width_v <= 0.020 + 1e-12
    assert not branch.resampled


def test_irregular_sampling_keeps_original_index_mapping_and_drift_fit():
    data = lsv(irregular=True, drift_per_v=0.41)
    branch = prepare_branch(split_scan_branches(data)[0], data.metadata, AESWConfig())
    assert branch.resampled
    assert np.ptp(np.diff(branch.progress_v)) < 1e-12
    assert branch.original_indices[0] == 0
    assert branch.original_indices[-1] == len(data.time_s) - 1
    assert np.max(np.abs(data.potential_v[branch.original_indices] - branch.potential_v)) <= branch.max_sampling_gap_v / 2
    assert branch.background_fit.fit.slope == pytest.approx(0.41, abs=1e-12)
    assert not branch.raw_corrected.flags.writeable
    assert not branch.corrected.flags.writeable


def test_configured_background_is_robust_and_mad_uses_raw_residuals():
    data = lsv(drift_per_v=0.32, noise=0.001)
    current = data.current_a.copy()
    current[[35, 49, 63]] += 0.00008
    data = replace(data, current_a=current)
    config = AESWConfig(preprocess=PreprocessConfig(oxidation_stable_range_v=(0.83, 1.02)))
    (raw,) = split_scan_branches(data)
    branch = prepare_branch(raw, data.metadata, config)
    fit = branch.background_fit
    assert fit.fit.slope == pytest.approx(0.32, abs=0.01)
    mask = (raw.potential_v >= fit.potential_span.start_v) & (raw.potential_v <= fit.potential_span.end_v)
    assert fit.noise_sigma == pytest.approx(mad_sigma(branch.raw_corrected[mask]), abs=1e-14)
    assert not fit.auto_selected


def test_large_data_gap_is_not_interpolated_as_reaction():
    data = lsv()
    select = (data.potential_v < 1.0) | (data.potential_v > 1.2)
    gapped = ElectrochemData(data.time_s[select], data.potential_v[select], data.current_a[select], metadata=data.metadata)
    with pytest.raises(BranchPreparationError, match="sampling gap"):
        prepare_branch(split_scan_branches(gapped)[0], gapped.metadata, AESWConfig())
    assert analyze_esw(gapped).status == "FAIL"


def test_shared_publication_style_is_scoped():
    from matplotlib import rcParams

    original = rcParams["axes.prop_cycle"]
    with publication_style({"font.size": 11}):
        assert rcParams["font.size"] == 11
        assert set(rcParams["axes.prop_cycle"].keys) == {"color", "linestyle"}
    assert rcParams["axes.prop_cycle"] == original

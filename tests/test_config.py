from dataclasses import replace
from pathlib import Path

import pytest
from yaml import YAMLError

from echem_screening.aesw import AESWConfig, CurrentMode, load_config
from echem_screening.aesw.config import EventConfig, PreprocessConfig, ThresholdConfig
from echem_screening.io import ExperimentMetadata


def test_default_yaml_matches_python_defaults():
    path = Path(__file__).resolve().parents[1] / "configs" / "aesw.default.yaml"
    assert load_config(path) == AESWConfig()


@pytest.mark.parametrize("text, message", [
    ("threshold:\n  min_width_v: '0.03'", "min_width_v"),
    ("threshold:\n  min_width_v: true", "min_width_v"),
    ("threshold:\n  min_width_v: .nan", "min_width_v"),
    ("preprocess:\n  smooting_width_v: 0.02", "unknown field"),
    ("events:\n  overlap_half_widths_v: [0.02, 0.02]", "unique"),
    ("preprocess:\n  oxidation_stable_range_v: [0.7, 0.2]", "stable ranges"),
    ("mode: current", "explicit current_threshold_a"),
])
def test_invalid_yaml_configuration_is_rejected(tmp_path, text, message):
    path = tmp_path / "invalid.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_yaml_rejects_duplicate_fields(tmp_path):
    path = tmp_path / "duplicate.yaml"
    path.write_text("threshold:\n  min_width_v: 0.03\n  min_width_v: 0.05\n", encoding="utf-8")
    with pytest.raises(YAMLError, match="duplicate"):
        load_config(path)


def test_direct_configuration_is_checked_and_canonicalized():
    settings = PreprocessConfig(oxidation_stable_range_v=[0, 0.5])
    assert settings.oxidation_stable_range_v == (0.0, 0.5)
    config = AESWConfig(mode="current", preprocess=settings, threshold=ThresholdConfig(current_threshold_a=0.001))
    assert config.mode is CurrentMode.CURRENT
    assert config.absolute_threshold == 0.001
    assert config.mode.signal_unit == "A"
    with pytest.raises(ValueError, match="bridged dips must be shorter"):
        replace(config, events=EventConfig(max_bridged_dip_v=0.06))


def test_metadata_defaults_fill_missing_values_and_reject_conflicts():
    measurement = ExperimentMetadata(electrode_area_cm2=0.37, reference_electrode="Li/Li+")
    assert measurement.with_defaults(ExperimentMetadata(scan_rate_v_s=0.1)).scan_rate_v_s == 0.1
    with pytest.raises(ValueError, match="electrode_area_cm2"):
        measurement.with_defaults(ExperimentMetadata(electrode_area_cm2=1.0))

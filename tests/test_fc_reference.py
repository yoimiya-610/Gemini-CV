"""Reference-scale tests for the Fc midpoint.

The Fc/Fc⁺ potential against Li/Li⁺ must never be a constant in this code base.
These tests pin that rule: a value appears only when the acquisition is already
on the lithium scale or a measured conversion was supplied, and every other case
is reported as unavailable with a reason.

No acquisition is involved, so nothing here depends on simulated data.
"""

import pytest

from echem_screening.fc import FcConfig
from echem_screening.fc.reference import is_lithium_reference, li_reference_midpoint, reference_key


def calibration(label="Ag/Ag+", value=3.24, uncertainty=0.05):
    from echem_screening.fc.models import ReferenceCalibration

    return ReferenceCalibration(label, value, uncertainty)


def test_reference_labels_are_compared_without_typography():
    assert reference_key("Li/Li⁺") == reference_key("Li/Li+")
    assert reference_key(" li / li+ ") == reference_key("Li/Li+")
    assert is_lithium_reference("Li/Li+", FcConfig())
    assert is_lithium_reference("Li/Li⁺", FcConfig())
    assert is_lithium_reference("Li+/Li", FcConfig())
    assert not is_lithium_reference("Ag/Ag+", FcConfig())


def test_a_lithium_acquisition_needs_no_conversion():
    result = li_reference_midpoint(0.010, "Li/Li+", None, FcConfig())
    assert result.value_v == pytest.approx(0.010)
    assert result.uncertainty_v is None
    assert not result.flags


def test_an_unknown_reference_withholds_the_value():
    result = li_reference_midpoint(0.010, "Ag/Ag+", None, FcConfig())
    assert result.value_v is None
    assert [flag.code for flag in result.flags] == ["FC_LI_REFERENCE_UNAVAILABLE"]
    assert "Li/Li⁺" in result.flags[0].message


def test_a_missing_reference_withholds_the_value():
    result = li_reference_midpoint(0.010, None, None, FcConfig())
    assert result.value_v is None
    assert result.flags[0].code == "FC_LI_REFERENCE_UNAVAILABLE"


def test_the_conversion_is_the_measured_offset_not_a_constant():
    """Changing the calibration must change the answer; nothing is hardcoded."""
    first = li_reference_midpoint(0.010, "Ag/Ag+", calibration(value=3.20), FcConfig())
    second = li_reference_midpoint(0.010, "Ag/Ag+", calibration(value=3.45), FcConfig())
    assert first.value_v == pytest.approx(3.21)
    assert second.value_v == pytest.approx(3.46)
    assert first.value_v != second.value_v
    assert first.uncertainty_v == pytest.approx(0.05)


def test_a_withheld_midpoint_produces_no_conversion():
    result = li_reference_midpoint(None, "Ag/Ag+", calibration(), FcConfig())
    assert result.value_v is None
    assert not result.flags, "the missing midpoint is already reported by e_half_v"


def test_a_calibration_for_another_reference_is_rejected():
    result = li_reference_midpoint(0.010, "Ag/Ag+", calibration(label="Ag/AgCl"), FcConfig())
    assert result.value_v is None
    assert result.flags[0].code == "FC_CALIBRATION_REFERENCE_MISMATCH"
    assert result.flags[0].severity.value == "ERROR"


def test_an_unquantified_calibration_keeps_the_value_but_drops_the_precision():
    result = li_reference_midpoint(0.010, "Ag/Ag+", calibration(uncertainty=0.0), FcConfig())
    assert result.value_v == pytest.approx(3.25)
    assert result.uncertainty_v is None
    assert result.flags[0].code == "FC_CALIBRATION_UNCERTAINTY_UNQUANTIFIED"


def test_an_exact_calibration_is_accepted_when_the_config_allows_it():
    config = FcConfig(reference=type(FcConfig().reference)(calibration_uncertainty_required=False))
    result = li_reference_midpoint(0.010, "Ag/Ag+", calibration(uncertainty=0.0), config)
    assert result.uncertainty_v == 0.0
    assert not result.flags

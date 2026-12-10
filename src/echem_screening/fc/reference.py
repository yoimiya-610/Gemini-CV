"""Reference-scale handling for the Fc midpoint.

The Fc/Fc⁺ potential against Li/Li⁺ is a property of a formulation, not a
constant: it moves with solvent, salt, concentration and liquid junction. This
module therefore never writes a number into that field. It converts the midpoint
only when the acquisition is already reported against Li/Li⁺, or when a measured
calibration for the stated reference is supplied with an uncertainty.

Everything else is reported as unavailable, with the reason, so a missing
calibration can never be mistaken for a measured value.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from unicodedata import normalize

from .config import FcConfig
from .models import QCFlag, ReferenceCalibration, Severity

LI_CANONICAL = "Li/Li+"


def reference_key(label: str) -> str:
    """Normalise a reference label so superscripts and spacing do not matter."""
    text = normalize("NFKC", label).strip().casefold().replace(" ", "")
    return text.replace("⁺", "+").replace("＋", "+")


def is_lithium_reference(label: str | None, config: FcConfig) -> bool:
    if label is None:
        return False
    key = reference_key(label)
    return key == reference_key(LI_CANONICAL) or key in {
        reference_key(item) for item in config.reference.lithium_labels
    }


@dataclass(frozen=True, slots=True)
class LiReference:
    """The midpoint expressed against Li/Li⁺, or why it cannot be."""

    value_v: float | None
    uncertainty_v: float | None
    flags: tuple[QCFlag, ...] = ()

    @property
    def available(self) -> bool:
        return self.value_v is not None


def li_reference_midpoint(
    midpoint_v: float | None,
    reference: str | None,
    calibration: ReferenceCalibration | None,
    config: FcConfig,
) -> LiReference:
    """Express `midpoint_v` against Li/Li⁺ without inventing a constant.

    Sign convention: `ReferenceCalibration.potential_vs_li_v` is the potential of
    the stated reference against Li/Li⁺, so a midpoint reported against that
    reference becomes `E + E_ref` on the lithium scale.
    """
    if midpoint_v is None:
        return LiReference(None, None, ())
    if reference is None:
        return LiReference(None, None, (
            QCFlag(
                "FC_LI_REFERENCE_UNAVAILABLE",
                "The acquisition does not state a reference electrode, so the midpoint cannot be "
                "placed on a lithium scale.",
                Severity.WARNING,
            ),
        ))
    if is_lithium_reference(reference, config):
        # Already on the requested scale; the midpoint uncertainty already covers it.
        return LiReference(float(midpoint_v), None)
    if calibration is None:
        return LiReference(None, None, (
            QCFlag(
                "FC_LI_REFERENCE_UNAVAILABLE",
                f"The midpoint is reported against {reference} and no measured conversion to Li/Li⁺ "
                "was supplied. The lithium-referenced value is withheld rather than assumed.",
                Severity.WARNING,
            ),
        ))
    if reference_key(calibration.reference_electrode) != reference_key(reference):
        return LiReference(None, None, (
            QCFlag(
                "FC_CALIBRATION_REFERENCE_MISMATCH",
                f"The calibration was measured against {calibration.reference_electrode} but the "
                f"acquisition reports {reference}.",
                Severity.ERROR,
            ),
        ))
    value = float(midpoint_v) + float(calibration.potential_vs_li_v)
    if calibration.uncertainty_v > 0 and isfinite(calibration.uncertainty_v):
        return LiReference(value, float(calibration.uncertainty_v))
    if not config.reference.calibration_uncertainty_required:
        return LiReference(value, 0.0)
    return LiReference(value, None, (
        QCFlag(
            "FC_CALIBRATION_UNCERTAINTY_UNQUANTIFIED",
            "The supplied conversion has no stated uncertainty, so the lithium-referenced midpoint is "
            "reported without one.",
            Severity.WARNING,
        ),
    ))

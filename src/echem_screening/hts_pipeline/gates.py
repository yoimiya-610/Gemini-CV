"""Comparability and contamination gates applied before any calibration.

A gate decides whether an Fc result may be applied to an AESW acquisition. It
never changes either result. Blocking findings refuse calibration outright;
warnings travel with the record into routing.
"""

from __future__ import annotations

from datetime import datetime

from ..fc.reference import reference_key
from .config import ComparabilityConfig, HtsConfig
from .models import (
    CalibratedPeak, CalibratedWindow, CalibrationMode, CalibrationState, ConvertedPotential,
    FormulationBundle, GateFinding, GateSeverity, LoadedAcquisition, MeasurementRole,
    SideCalibration, UncertaintyStatus,
)


# Roles that may be calibrated against one another. A full CV contributes both
# directions, so it pairs with either side.
_COMPATIBLE = {
    MeasurementRole.AESW_ANODIC: frozenset({MeasurementRole.FC_BLANK, MeasurementRole.FC_SPIKED}),
    MeasurementRole.AESW_CATHODIC: frozenset({MeasurementRole.FC_BLANK, MeasurementRole.FC_SPIKED}),
    MeasurementRole.AESW_FULL_CV: frozenset({MeasurementRole.FC_BLANK, MeasurementRole.FC_SPIKED}),
}


def _finding(code: str, severity: GateSeverity, message: str, *, blocks: bool) -> GateFinding:
    return GateFinding(code, severity, message, blocks)


def contamination(acquisition: LoadedAcquisition) -> GateFinding | None:
    """Refuse calibration when the AESW acquisition itself contains ferrocene.

    Ferrocene oxidises inside the window the AESW measurement is trying to
    establish, so a contaminated acquisition cannot be calibrated into a formal
    result no matter how good the internal standard is.
    """
    entry = acquisition.entry
    if not entry.measurement_role.is_aesw:
        return None
    concentration = entry.fc_concentration_mm
    if concentration is None or concentration == 0:
        return None
    return _finding(
        "AESW_FC_CONTAMINATION", GateSeverity.BLOCKING,
        f"{entry.file_path.name} is declared as an AESW acquisition but carries "
        f"{concentration:g} mM ferrocene, which would distort the stability window.",
        blocks=True,
    )


def _same_reference(left: str | None, right: str | None) -> bool:
    if left is None or right is None:
        return False
    return reference_key(left) == reference_key(right)


def _hours_apart(left: datetime, right: datetime) -> float:
    return abs((left - right).total_seconds()) / 3600.0


def compare_pair(
    aesw: LoadedAcquisition,
    fc: LoadedAcquisition,
    config: ComparabilityConfig,
) -> tuple[GateFinding, ...]:
    """Check one AESW acquisition against the Fc acquisition it would be calibrated with."""
    findings: list[GateFinding] = []
    if aesw.entry.formulation_id != fc.entry.formulation_id:
        findings.append(_finding(
            "FORMULATION_MISMATCH", GateSeverity.BLOCKING,
            f"AESW formulation {aesw.entry.formulation_id!r} does not match the Fc formulation "
            f"{fc.entry.formulation_id!r}.",
            blocks=True,
        ))
    if not _same_reference(aesw.entry.reference_electrode, fc.entry.reference_electrode):
        findings.append(_finding(
            "REFERENCE_MISMATCH", GateSeverity.BLOCKING,
            f"the AESW acquisition reports {aesw.entry.reference_electrode!r} but the Fc calibration "
            f"reports {fc.entry.reference_electrode!r}.",
            blocks=True,
        ))
    if aesw.entry.working_electrode.casefold() != fc.entry.working_electrode.casefold():
        blocks = config.block_on_working_electrode_mismatch
        findings.append(_finding(
            "WORKING_ELECTRODE_MISMATCH",
            GateSeverity.BLOCKING if blocks else GateSeverity.WARNING,
            f"the working electrode differs ({aesw.entry.working_electrode!r} vs "
            f"{fc.entry.working_electrode!r}).",
            blocks=blocks,
        ))
    delta = abs(aesw.entry.temperature_c - fc.entry.temperature_c)
    if delta > config.temperature_tolerance_c:
        findings.append(_finding(
            "TEMPERATURE_MISMATCH", GateSeverity.WARNING,
            f"the acquisitions differ by {delta:.2f} °C, above the {config.temperature_tolerance_c:.2f} °C "
            "tolerance.",
            blocks=False,
        ))
    if _is_qre(aesw.entry.reference_electrode, config) and _hours_apart(
        aesw.entry.measurement_timestamp, fc.entry.measurement_timestamp,
    ) > config.qre_drift_hours:
        findings.append(_finding(
            "QRE_DRIFT_RISK", GateSeverity.WARNING,
            f"a quasi-reference was used and the acquisitions are more than {config.qre_drift_hours:g} h apart.",
            blocks=False,
        ))
    return tuple(findings)


def _is_qre(reference: str, config: ComparabilityConfig) -> bool:
    key = reference_key(reference)
    return any(reference_key(label) == key or reference_key(label) in key for label in config.qre_labels)


def check_bundle(bundle: FormulationBundle, config: HtsConfig) -> tuple[GateFinding, ...]:
    """Structural checks that apply to the formulation as a whole."""
    findings: list[GateFinding] = []
    if not bundle.aesw:
        findings.append(_finding(
            "NO_AESW_ACQUISITION", GateSeverity.BLOCKING,
            "the formulation has no AESW acquisition, so no window can be reported.",
            blocks=True,
        ))
    if not bundle.fc:
        findings.append(_finding(
            "NO_FC_ACQUISITION", GateSeverity.WARNING,
            "the formulation has no Fc acquisition, so no calibration can be applied.",
            blocks=False,
        ))
    for acquisition in bundle.aesw:
        found = contamination(acquisition)
        if found is not None:
            findings.append(found)
    for role in (MeasurementRole.AESW_ANODIC, MeasurementRole.AESW_CATHODIC, MeasurementRole.AESW_FULL_CV):
        rows = bundle.by_role(role)
        if len(rows) > 1 and len({item.entry.group_key for item in rows}) != len(rows):
            findings.append(_finding(
                "DUPLICATE_AESW_ROLE", GateSeverity.BLOCKING,
                f"more than one {role.value} acquisition shares a calibration group, so the pairing is ambiguous.",
                blocks=True,
            ))
    return tuple(findings)

def pair_acquisitions(
    bundle: FormulationBundle,
    config: HtsConfig,
) -> tuple[tuple[LoadedAcquisition, LoadedAcquisition], ...]:
    """Bind each AESW acquisition to the Fc acquisition in its calibration group.

    The binding is explicit: the same `calibration_group_id`. A group that holds
    more than one AESW role or more than one Fc role cannot be bound unambiguously
    and is skipped, leaving the formulation without a calibration.
    """
    pairs: list[tuple[LoadedAcquisition, LoadedAcquisition]] = []
    for group in bundle.calibration_groups:
        members = [item for item in bundle.acquisitions if item.entry.group_key == group]
        aesw = [item for item in members if item.entry.measurement_role.is_aesw]
        fc = [item for item in members if item.entry.measurement_role.is_fc]
        if len(aesw) == 1 and len(fc) == 1:
            pairs.append((aesw[0], fc[0]))
    return tuple(pairs)

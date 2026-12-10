"""Oxidation/reduction peak pairing with ohmic-drop corrected separation.

The corrected separation follows the protocol definition:

    ΔEp_corr = (E_pa - E_pc) - (|I_pa| + |I_pc|) R_u

and is reported only when `R_u` is known and the acquisition was not already
compensated by the instrument. The current ratio is defined as `|I_pc / I_pa|`
using the background-corrected currents, and every pair keeps the definition
it used so the number cannot be misread.
"""

import numpy as np

from .config import FcConfig
from .models import CyclePeak, EvidenceLevel, PeakPair, QCFlag, Severity


def ohmic_separation_v(I_pa: float, I_pc: float, resistance_ohm: float) -> float:
    """Reduction of the measured peak separation caused by ohmic drop.

    `I_pa` and `I_pc` are in amperes and `resistance_ohm` in ohms, so the
    result is in volts. The interfacial potential is `E - I R`, which lowers
    the anodic peak and raises the cathodic one, so the true separation is
    smaller than the measured one by `(|I_pa| + |I_pc|) R`.
    """
    return (abs(I_pa) + abs(I_pc)) * resistance_ohm


def corrected_peak_potential(peak: CyclePeak, resistance_ohm: float | None) -> float:
    """Interfacial potential of a peak after removing the ohmic drop."""
    if resistance_ohm is None:
        return peak.potential_v
    return peak.potential_v - peak.corrected_current_a * resistance_ohm


def make_pairs(
    anodic: tuple[CyclePeak, ...],
    cathodic: tuple[CyclePeak, ...],
    *,
    level: EvidenceLevel,
    resistance_ohm: float | None,
    temperature_k: float,
    config: FcConfig,
) -> tuple[tuple[PeakPair, ...], tuple[QCFlag, ...]]:
    """Enumerate compatible pairs and rank them by explainable evidence."""
    settings = config.pairing
    flags: list[QCFlag] = []
    resistance = resistance_ohm
    high_ir = resistance is not None and resistance > 50.0
    theoretical_unit = 8.314462618 * temperature_k / 96485.33212
    pairs = []
    for a in anodic:
        for c in cathodic:
            raw = a.potential_v - c.potential_v
            corrected = None if resistance is None else raw - ohmic_separation_v(
                a.corrected_current_a, c.corrected_current_a, resistance
            )
            delta = raw if corrected is None else corrected
            bound = settings.extended_separation_v if high_ir else settings.maximum_separation_v
            if delta > bound or delta < -bound:
                continue
            pair_flags = list(dict.fromkeys((*a.qc_flags, *c.qc_flags)))
            if delta <= 0:
                pair_flags.append(QCFlag(
                    "FC_NONPOSITIVE_PEAK_SEPARATION",
                    "The pair has a nonpositive signed peak separation.",
                    Severity.ERROR, delta, "V",
                ))
                if corrected is not None and raw > 0:
                    pair_flags.append(QCFlag(
                        "OVERCOMPENSATION_POSSIBLE",
                        "The ohmic correction reverses the measure peak order.",
                        Severity.ERROR,
                    ))
            if high_ir and max(abs(raw), abs(delta)) > settings.maximum_separation_v:
                pair_flags.append(QCFlag(
                    "FC_PAIR_SEARCH_EXTENDED_FOR_IR",
                    "An iR-broadened pair lies beyond the normal search band.",
                    Severity.INFO,
                ))
            ratio = None
            if a.corrected_current and c.corrected_current:
                if a.corrected_current > 0 and c.corrected_current > 0:
                    ratio = abs(c.corrected_current / a.corrected_current)
                else:
                    pair_flags.append(QCFlag(
                        "FC_PEAK_POLARITY_INCONSISTENT",
                        "The selected peak currents have incompatible corrected signs.",
                        Severity.ERROR,
                    ))
            if ratio is not None and ratio < settings.instability_ratio:
                pair_flags.append(QCFlag(
                    "FC_INSTABILITY_POSSIBLE",
                    f"The return peak is weak relative to the oxidation peak (ratio {ratio:.2f}).",
                    Severity.WARNING, ratio,
                ))
            if ratio is not None and ratio > settings.maximum_ratio:
                pair_flags.append(QCFlag(
                    "FC_RATIO_HIGH",
                    f"The return peak exceeds the oxidation peak (ratio {ratio:.2f}).",
                    Severity.WARNING, ratio,
                ))
            midpoint = (a.potential_v + c.potential_v) / 2.0
            midpoint_corrected = None
            if resistance is not None:
                midpoint_corrected = (corrected_peak_potential(a, resistance)
                                      + corrected_peak_potential(c, resistance)) / 2.0
            shift = None if corrected is None else corrected - raw
            pairs.append(PeakPair(
                pair_id=f"{a.peak_id}|{c.peak_id}",
                anodic=a,
                cathodic=c,
                delta_ep_raw_v=float(raw),
                delta_ep_corr_v=None if corrected is None else float(corrected),
                midpoint_raw_v=float(midpoint),
                midpoint_corrected_v=midpoint_corrected,
                midpoint_candidate_v=float(midpoint),
                current_ratio=None if ratio is None else float(ratio),
                ir_shift_v=None if shift is None else float(shift),
                theoretical_delta_ep_v=float(2.22 * theoretical_unit),
                theoretical_half_width_v=float(2.20 * theoretical_unit),
                evidence_level=level,
                flags=tuple(pair_flags),
            ))
    pairs.sort(key=lambda item: _rank(item, settings))
    return tuple(pairs), tuple(flags)


def _rank(pair: PeakPair, settings) -> tuple:
    """Deterministic ordering: fewest errors, closest to the reference features."""
    errors = sum(flag.severity is Severity.ERROR for flag in pair.flags)
    separation = abs(pair.delta_ep_v - pair.theoretical_delta_ep_v)
    ratio = abs((pair.current_ratio or 1.0) - 1.0)
    return (errors, round(separation / max(settings.deviation_sigma_v, 1e-12), 6),
            round(ratio / max(settings.ratio_sigma, 1e-12), 6),
            pair.anodic.source_index, pair.cathodic.source_index)


def pairing_quality(pair: PeakPair, config: FcConfig) -> tuple[float, str | None]:
    """Score the pairing itself from separation, ratio and half-width agreement.

    These are soft references. A dense electrolyte may legitimately show a
    larger separation or a ratio away from one, so a poor score lowers
    confidence and never deletes the candidate.
    """
    settings = config.pairing
    parts = []
    reasons = []
    separation_penalty = abs(pair.delta_ep_v - pair.theoretical_delta_ep_v)
    parts.append(float(np.exp(-0.5 * (separation_penalty / settings.deviation_sigma_v) ** 2)))
    if pair.current_ratio is None:
        reasons.append("the current ratio is unavailable")
        parts.append(0.0)
    else:
        parts.append(float(np.exp(-0.5 * ((pair.current_ratio - 1.0) / settings.ratio_sigma) ** 2)))
    halves = [pair.anodic.half_width_v, pair.cathodic.half_width_v]
    if all(item is not None for item in halves):
        dev = abs(halves[0] - halves[1]) / max(halves[0], halves[1], 1e-12)
        if dev > settings.half_width_tolerance:
            reasons.append("the two half-widths disagree")
        parts.append(float(np.exp(-0.5 * (dev / settings.half_width_tolerance) ** 2)))
    else:
        reasons.append("a half-width is unavailable")
        parts.append(0.0)
    score = float(np.mean(parts)) if parts else 0.0
    return score, ("; ".join(reasons) if reasons else None)

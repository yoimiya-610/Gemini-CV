"""Explainable attribution scoring with explicit evidence levels.

The score is a weighted sum of six evidence components. A component that was
not measured contributes zero and the denominator is always one, so a sample
without a blank or a concentration series can never reach a high score by
having its missing weight redistributed. A per-level ceiling then caps the
total, and multiplicative deductions account for unresolved ambiguity, peak
overlap, poor data quality and drift.

The number is an engineering screening score. It is not a statistical
probability and must not be read as one.
"""

import numpy as np

from .config import FcConfig, FcWeights
from .models import EvidenceItem, EvidenceLevel, EvidenceState, ScoreBreakdown


def _component(name: str, weight: float, state: EvidenceState, score: float | None,
               reason: str | None) -> EvidenceItem:
    if state in (EvidenceState.NOT_PROVIDED, EvidenceState.UNUSABLE):
        return EvidenceItem(name, weight, state, 0.0, reason)
    if score is None:
        return EvidenceItem(name, weight, state, 0.0, reason or "no score could be computed")
    return EvidenceItem(name, weight, state, float(np.clip(score, 0.0, 1.0)), reason)


def weight_total(weights: FcWeights) -> float:
    return float(sum(getattr(weights, name) for name in (
        "concentration", "blank", "pairing", "signal_quality", "repeatability", "scan_rate")))


def raw_score(items: tuple[EvidenceItem, ...]) -> float:
    """Weighted sum with a fixed denominator of one."""
    return float(sum(item.weight * (item.score or 0.0) for item in items))


def score(
    *,
    concentration: tuple[EvidenceState, float | None, str | None],
    blank: tuple[EvidenceState, float | None, str | None],
    pairing: tuple[EvidenceState, float | None, str | None],
    signal_quality: tuple[EvidenceState, float | None, str | None],
    repeatability: tuple[EvidenceState, float | None, str | None],
    scan_rate: tuple[EvidenceState, float | None, str | None],
    level: EvidenceLevel,
    config: FcConfig,
    gap_v: float | None = None,
    overlap: float | None = None,
    quality: float | None = None,
    spike_drift: bool = False,
    reference_drift: bool = False,
) -> ScoreBreakdown:
    """Assemble the six components, cap by evidence level and apply deductions."""
    settings = config.scoring
    weights = settings.weights
    items = (
        _component("concentration", weights.concentration, *concentration),
        _component("blank", weights.blank, *blank),
        _component("pairing", weights.pairing, *pairing),
        _component("signal_quality", weights.signal_quality, *signal_quality),
        _component("repeatability", weights.repeatability, *repeatability),
        _component("scan_rate", weights.scan_rate, *scan_rate),
    )
    total = weight_total(weights)
    if total <= 0:
        raise ValueError("the configured evidence weights sum to zero")
    normalised = tuple(
        EvidenceItem(item.name, item.weight / total, item.state, item.score, item.reason) for item in items
    )
    base = raw_score(normalised)
    cap = settings.level_caps[int(level)]
    deductions: list[str] = []
    factor = 1.0

    # Unresolved competition between the leading candidates.
    if gap_v is not None:
        if gap_v >= settings.gap_full_score:
            gap_factor = 1.0
        elif gap_v <= settings.gap_minimum_score:
            gap_factor = settings.gap_floor_factor
        else:
            span = settings.gap_full_score - settings.gap_minimum_score
            scaled = (gap_v - settings.gap_minimum_score) / span if span > 0 else 1.0
            gap_factor = settings.gap_floor_factor + (1.0 - settings.gap_floor_factor) * scaled
        if gap_factor < 1.0:
            deductions.append(f"leading candidates are only {gap_v:.3f} apart in attribution score")
            factor *= gap_factor
    if overlap is not None and overlap > 0:
        deduction = settings.overlap_penalty * float(np.clip(overlap, 0.0, 1.0))
        if deduction > 0:
            deductions.append("peak overlap reduces the separation of the pair")
            factor *= 1.0 - deduction
    if quality is not None and quality < 1.0:
        deduction = settings.quality_penalty * (1.0 - float(np.clip(quality, 0.0, 1.0)))
        if deduction > 0:
            deductions.append("signal quality limits the confidence of the peak positions")
            factor *= 1.0 - deduction
    if spike_drift:
        deductions.append("the spiked background drifts during the acquisition")
        factor *= settings.spike_drift_factor
    if reference_drift:
        deductions.append("the reference potential is not independently stable")
        factor *= settings.reference_drift_factor
    factor = float(np.clip(factor, 0.0, 1.0))
    return ScoreBreakdown(normalised, base, cap, level, tuple(deductions), factor)


def signal_quality_score(snr: float | None, symmetry: float | None, overlap: bool, config: FcConfig) -> float:
    """Combine signal-to-noise, overlap and an extreme-asymmetry check.

    A diffusion-controlled peak legitimately has a longer falling side, so mild
    asymmetry is not a defect and is not penalised. Only a shape far outside the
    diffusion regime (near-zero or very large ratio) reduces the score.
    """
    if snr is None:
        return 0.0
    snr_fraction = float(np.clip(snr / 10.0, 0.0, 1.0))
    overlap_fraction = 0.5 if overlap else 1.0
    if symmetry is None or 0.3 <= symmetry <= 6.0:
        shape_fraction = 1.0
    else:
        shape_fraction = 0.4
    return float(np.mean((snr_fraction, overlap_fraction, shape_fraction)))


def overlap_fraction(peaks, config: FcConfig) -> float:
    if not peaks:
        return 0.0
    return float(sum(1 for peak in peaks if peak.overlap) / len(peaks))

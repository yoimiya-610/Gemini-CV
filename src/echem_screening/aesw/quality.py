"""Explainable heuristic quality and status aggregation."""

from dataclasses import dataclass, fields

from .config import AESWConfig
from .models import Method, MethodResult, PreparedBranch, QualityComponent, QualityScore, ReactionClass, ReactionEvent, Status


@dataclass(frozen=True, slots=True)
class MethodAgreement:
    fraction: float
    reason: str | None
    spread_v: float | None = None


def method_agreement(results: dict[Method, MethodResult], tolerance_v: float) -> MethodAgreement:
    accepted = tuple(result.potential_v for result in results.values() if result.potential_v is not None)
    spread = max(accepted) - min(accepted) if len(accepted) >= 2 else None
    if spread is not None and spread > tolerance_v + 1e-12:
        return MethodAgreement(0.0, f"method onsets differ by {spread:.4f} V (limit {tolerance_v:.4f} V)", spread)
    if results[Method.THRESHOLD].potential_v is None:
        return MethodAgreement(0.0, "the primary threshold onset is unresolved", spread)
    if len(accepted) < 2:
        return MethodAgreement(0.35, "neither auxiliary method corroborated the threshold onset")
    if len(accepted) == 2:
        return MethodAgreement(0.75, "one auxiliary method was unavailable for this event", spread)
    return MethodAgreement(1.0, None, spread)


def score_quality(
    branch: PreparedBranch | None,
    config: AESWConfig,
    *,
    event: ReactionEvent | None = None,
    first_boundary: bool = False,
    threshold: float | None = None,
    agreement: MethodAgreement | None = None,
    observation_fraction: float = 1.0,
    failure: str | None = None,
) -> QualityScore:
    """Score applicable evidence on 0–100. Missing repeat data carries no penalty."""
    values: dict[str, tuple[float, str | None]] = {}
    if branch is None or failure is not None:
        message = failure or "no branch could be evaluated"
        values = {name: (0.0, message) for name in ("signal_to_noise", "background_fit", "observation", "classification")}
    else:
        assert threshold is not None
        background = branch.background_fit
        maximum = threshold if event is None else event.max_directional_signal
        noise = background.noise_sigma
        fraction = min(1.0, maximum / (noise * config.quality.snr_target)) if noise > 0 else 1.0
        values["signal_to_noise"] = (fraction, "signal-to-noise ratio is below the target" if fraction < 1 else None)

        settings = config.preprocess
        uncertainty = max(background.systematic_error / (settings.background_systematic_fraction * threshold),
                          background.endpoint_prediction_sigma / (settings.background_prediction_sigma_fraction * threshold))
        background_fraction = 1.0 / max(1.0, uncertainty)
        reason = None if background_fraction == 1 else "background residual structure or extrapolation is uncertain"
        if background.auto_selected and event is not None and branch.to_progress(event.span.start_v) <= branch.stable_end_progress_v:
            background_fraction = min(0.4, background_fraction)
            reason = "the event starts inside or before the automatic background interval"
        values["background_fit"] = (background_fraction, reason)
        if agreement is not None:
            values["method_agreement"] = (agreement.fraction, agreement.reason)
        values["observation"] = (observation_fraction, "insufficient recovery or terminal observation" if observation_fraction < 1 else None)
        if event is not None:
            classification = event.classification
            if classification is ReactionClass.OVERLAPPED:
                values["classification"] = (0.20, "shoulder and envelope evidence indicate a peak overlapping sustained reaction")
            elif classification is ReactionClass.AMBIGUOUS and not (first_boundary and event.terminal_dropout):
                values["classification"] = (0.20, "the reaction could not be classified reliably")
            elif event.starts_above_threshold:
                values["classification"] = (0.20, "the reaction is present before its onset can be observed")
            else:
                values["classification"] = (1.0, None)
    return _weighted_score(values, config)


def score_acquisition(quality: QualityScore, fraction: float | None, config: AESWConfig) -> QualityScore:
    if fraction is None or quality.score == 0:
        return quality
    values = {item.name: (item.fraction, item.reason) for item in quality.components}
    values["repeatability"] = (fraction, "changes between comparable cycles" if fraction < 1 else None)
    return _weighted_score(values, config)


def _weighted_score(values: dict[str, tuple[float, str | None]], config: AESWConfig) -> QualityScore:
    weights = config.quality.weights
    applicable = [(item.name, getattr(weights, item.name)) for item in fields(weights) if item.name in values]
    total = sum(weight for _, weight in applicable)
    components = tuple(
        QualityComponent(name, fraction, 100.0 * weight / total if total else 0.0,
                         100.0 * weight * fraction / total if total else 0.0, reason)
        for name, weight in applicable
        for fraction, reason in (values[name],)
    )
    score = min(100.0, sum(component.points for component in components))
    deductions = tuple(dict.fromkeys(item.reason for item in components if item.reason is not None and item.max_points > 0))
    return QualityScore(score, components, deductions)


def aggregate_status(statuses: tuple[Status, ...]) -> Status:
    if not statuses or all(status is Status.FAIL for status in statuses):
        return Status.FAIL
    if all(status is statuses[0] for status in statuses):
        return statuses[0]
    return Status.REVIEW


def recommended_action(status: Status) -> str:
    return {
        Status.PASS: "Use the operational boundaries with their reported conditions and diagnostic evidence.",
        Status.REVIEW: "Review the candidate boundaries, background fit, and available scan coverage.",
        Status.FAIL: "Verify the acquisition, metadata, and stable interval, then repeat the analysis.",
        Status.OUT_OF_RANGE: "Report the one-sided limit at its effective threshold and extend the scan if appropriate.",
    }[status]

"""Interpret an uncalibrated model score without claiming authenticity."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PredictionSummary:
    label: str
    message: str
    level: str


def summarize_prediction(fake_score: float) -> PredictionSummary:
    if not math.isfinite(fake_score) or not 0 <= fake_score <= 1:
        raise ValueError("The model score must be finite and between 0 and 1.")
    if 0.4 <= fake_score <= 0.6:
        return PredictionSummary(
            "Inconclusive", "The model score is near its decision boundary.", "warning"
        )
    if fake_score > 0.6:
        return PredictionSummary(
            "Manipulation suspected",
            "The model found patterns associated with manipulation. This is not a verified finding.",
            "error",
        )
    return PredictionSummary(
        "Authenticity unverified",
        "The model found few manipulation signals. It can miss deepfakes, even at a very low score.",
        "warning",
    )

"""Turn a calibrated face score into LIKELY REAL / UNCERTAIN / LIKELY FAKE."""

from dataclasses import dataclass
import math

INFERENCE_RUNTIME_VERSION = 3


@dataclass(frozen=True)
class PredictionSummary:
    label: str
    message: str
    level: str


def summarize_prediction(fake_score: float, low: float = 0.4, high: float = 0.6) -> PredictionSummary:
    """``low``/``high`` bound the UNCERTAIN zone. The shipped model stores
    validation-derived bounds in its checkpoint (see src/finalize_model.py)."""
    if not math.isfinite(fake_score) or not 0 <= fake_score <= 1:
        raise ValueError("The model score must be finite and between 0 and 1.")
    if not 0 < low <= 0.5 <= high < 1:
        raise ValueError("Decision bounds must satisfy 0 < low <= 0.5 <= high < 1.")
    if fake_score >= high:
        return PredictionSummary(
            "Likely fake",
            "The model found patterns associated with face manipulation. This is evidence, not proof.",
            "error",
        )
    if fake_score <= low:
        return PredictionSummary(
            "Likely real",
            "The model found few manipulation signals. It can still miss deepfakes, "
            "especially methods unlike its training data. This is evidence, not proof.",
            "success",
        )
    return PredictionSummary(
        "Uncertain", "The score is in the zone where the model makes many mistakes on validation data.", "warning"
    )

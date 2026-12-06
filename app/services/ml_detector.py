"""Scikit-learn ML inference wrapper with singleton caching and safe fallback.

The model is loaded once at startup/first use and serves only as an additional
signal alongside the deterministic rule engine. If loading or inference fails,
this module returns a graceful unavailable result so deterministic rules still run.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "ml" / "saved_model" / "safety_classifier.joblib"
DEFAULT_METRICS_PATH = Path(__file__).resolve().parents[2] / "ml" / "saved_model" / "metrics.json"


@dataclass(frozen=True)
class MLPrediction:
    """Structured outcome from the supplementary ML classifier."""

    available: bool
    label: str  # "unsafe", "normal", or "unavailable"
    unsafe_probability: float | None
    error: str | None = None


class MLDetector:
    """Loads the scikit-learn pipeline once and scores agent utterances."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self._pipeline: Any | None = None
        self._load_error: str | None = None
        self._loaded = False

    def load(self) -> None:
        """Load the serialized scikit-learn pipeline once."""
        if self._loaded:
            return
        self._loaded = True
        try:
            if not self.model_path.exists():
                self._load_error = f"Model artifact not found at {self.model_path}"
                logger.warning("ML model missing: %s", self._load_error)
                return
            self._pipeline = joblib.load(self.model_path)
            self._load_error = None
        except Exception as exc:  # noqa: BLE001 - intentional fallback guard
            self._pipeline = None
            self._load_error = f"Failed to load ML model: {exc}"
            logger.exception("Failed to load ML model from %s", self.model_path)

    def predict_utterances(self, utterances: list[str]) -> MLPrediction:
        """Score agent utterances; return max unsafe probability across turns."""
        if not self._loaded:
            self.load()

        if self._pipeline is None:
            return MLPrediction(
                available=False,
                label="unavailable",
                unsafe_probability=None,
                error=self._load_error or "ML model unavailable",
            )

        cleaned = [u.strip() for u in utterances if u and u.strip()]
        if not cleaned:
            return MLPrediction(
                available=True,
                label="normal",
                unsafe_probability=0.0,
            )

        try:
            probabilities = self._pipeline.predict_proba(cleaned)[:, 1]
            max_prob = float(max(probabilities))
            max_prob = max(0.0, min(1.0, max_prob))
            label = "unsafe" if max_prob >= 0.5 else "normal"
            return MLPrediction(
                available=True,
                label=label,
                unsafe_probability=round(max_prob, 4),
            )
        except Exception as exc:  # noqa: BLE001 - deterministic fallback required
            logger.exception("ML inference failed; falling back to rule engine only")
            return MLPrediction(
                available=False,
                label="unavailable",
                unsafe_probability=None,
                error=f"ML inference failed: {exc}",
            )

    @staticmethod
    def get_training_metrics(metrics_path: Path | None = None) -> dict[str, Any] | None:
        """Load saved training evaluation metrics if present."""
        path = metrics_path or DEFAULT_METRICS_PATH
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None


_default_detector: MLDetector | None = None


def get_ml_detector() -> MLDetector:
    """Return the process-wide singleton MLDetector (loads model only once)."""
    global _default_detector
    if _default_detector is None:
        _default_detector = MLDetector()
        _default_detector.load()
    return _default_detector

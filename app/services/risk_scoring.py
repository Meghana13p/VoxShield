"""Explainable risk scoring engine for VoxShield compliance audits.

Formula (normalized to 0..100):
    1. Severity-Weighted Violation Score:
       - Severity weights: low=15.0, medium=32.0, high=55.0, critical=80.0
       - Sort violations by (weight, confidence) descending.
       - Primary violation contributes: 1.0 * weight * confidence
       - Each additional violation contributes: 0.35 * weight * confidence
    2. Repetition Penalty:
       - Each repeated occurrence of the same policy_id adds +8.0 points.
    3. ML Signal Adjustment (corroborating signal only):
       - When rule violations exist: +8.0 * ml_probability
       - When no rule violations exist: +20.0 * ml_probability (capped in Low band)
       - When ML inference is unavailable (None): +0.0
    4. Critical Invariant Guard:
       - If any critical violation is present, score >= 75.0 (Critical band).
    5. Clamp final score to [0.0, 100.0] and assign severity:
       - 0-24:   Low
       - 25-49:  Medium
       - 50-74:  High
       - 75-100: Critical
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from app.services.policy_engine import Violation

SEVERITY_WEIGHTS: dict[str, float] = {
    "low": 15.0,
    "medium": 32.0,
    "high": 55.0,
    "critical": 80.0,
}

ADDITIONAL_VIOLATION_FACTOR = 0.35
REPETITION_PENALTY_PER_EXTRA = 8.0
ML_CORROBORATION_WEIGHT = 8.0
ML_SOLO_WEIGHT = 20.0
CRITICAL_INVARIANT_FLOOR = 75.0


@dataclass(frozen=True)
class RiskAssessment:
    """Final risk score, severity band, and explainable score breakdown."""

    risk_score: float
    risk_severity: str
    breakdown: dict[str, Any]


def classify_severity(score: float) -> str:
    """Map a numeric score in [0, 100] to Low/Medium/High/Critical."""
    if score < 0.0 or score > 100.0:
        raise ValueError(f"Risk score must be between 0 and 100, got {score}.")
    if score < 25.0:
        return "Low"
    if score < 50.0:
        return "Medium"
    if score < 75.0:
        return "High"
    return "Critical"


def calculate_risk_score(
    violations: list[Violation],
    ml_unsafe_probability: float | None = None,
) -> RiskAssessment:
    """Compute an explainable risk score in [0, 100] from violations and ML probability."""
    if ml_unsafe_probability is not None:
        ml_prob = max(0.0, min(1.0, float(ml_unsafe_probability)))
    else:
        ml_prob = None

    primary_score = 0.0
    additional_score = 0.0
    repetition_penalty = 0.0
    critical_floor_applied = False

    if violations:
        sorted_violations = sorted(
            violations,
            key=lambda v: (SEVERITY_WEIGHTS.get(v.severity.lower(), 15.0), v.confidence),
            reverse=True,
        )
        for idx, violation in enumerate(sorted_violations):
            weight = SEVERITY_WEIGHTS.get(violation.severity.lower(), 15.0)
            conf = max(0.0, min(1.0, float(violation.confidence)))
            contribution = weight * conf
            if idx == 0:
                primary_score = contribution
            else:
                additional_score += ADDITIONAL_VIOLATION_FACTOR * contribution

        counts = Counter(v.policy_id for v in violations)
        repeated_extras = sum(max(0, count - 1) for count in counts.values())
        repetition_penalty = repeated_extras * REPETITION_PENALTY_PER_EXTRA

        ml_adjustment = (ML_CORROBORATION_WEIGHT * ml_prob) if ml_prob is not None else 0.0
    else:
        ml_adjustment = (ML_SOLO_WEIGHT * ml_prob) if ml_prob is not None else 0.0

    raw_score = primary_score + additional_score + repetition_penalty + ml_adjustment

    if any(v.severity.lower() == "critical" for v in violations) and raw_score < CRITICAL_INVARIANT_FLOOR:
        raw_score = CRITICAL_INVARIANT_FLOOR
        critical_floor_applied = True

    final_score = round(max(0.0, min(100.0, raw_score)), 2)
    severity = classify_severity(final_score)

    return RiskAssessment(
        risk_score=final_score,
        risk_severity=severity,
        breakdown={
            "primary_violation_score": round(primary_score, 2),
            "additional_violations_score": round(additional_score, 2),
            "repetition_penalty": round(repetition_penalty, 2),
            "ml_adjustment": round(ml_adjustment, 2),
            "ml_unsafe_probability": round(ml_prob, 4) if ml_prob is not None else None,
            "critical_floor_applied": critical_floor_applied,
            "violation_count": len(violations),
            "final_score": final_score,
            "risk_severity": severity,
        },
    )

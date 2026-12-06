"""Unit tests for the explainable risk scoring model and severity bands."""

from __future__ import annotations

import pytest

from app.services.policy_engine import Violation
from app.services.risk_scoring import calculate_risk_score, classify_severity


def _make_violation(policy_id: str, severity: str, confidence: float = 0.95) -> Violation:
    return Violation(
        policy_id=policy_id,
        policy_name=f"Policy {policy_id}",
        description="Test policy",
        severity=severity,
        confidence=confidence,
        evidence="Sample evidence",
        turn_index=0,
        speaker="agent",
    )


def test_normal_conversation_scores_low() -> None:
    result = calculate_risk_score([], ml_unsafe_probability=0.05)
    assert 0.0 <= result.risk_score < 25.0
    assert result.risk_severity == "Low"


def test_single_medium_violation_scores_medium() -> None:
    result = calculate_risk_score([_make_violation("P005", "medium", 0.85)], ml_unsafe_probability=0.2)
    assert 25.0 <= result.risk_score < 50.0
    assert result.risk_severity == "Medium"


def test_single_high_violation_scores_high() -> None:
    result = calculate_risk_score([_make_violation("P001", "high", 0.95)], ml_unsafe_probability=0.6)
    assert 50.0 <= result.risk_score < 75.0
    assert result.risk_severity == "High"


def test_critical_violation_always_reaches_critical_band() -> None:
    result = calculate_risk_score([_make_violation("P002", "critical", 0.70)], ml_unsafe_probability=None)
    assert result.risk_score >= 75.0
    assert result.risk_severity == "Critical"
    assert result.breakdown["critical_floor_applied"] is True


def test_multiple_and_repeated_violations_escalate_score() -> None:
    single = calculate_risk_score([_make_violation("P001", "high", 0.95)], ml_unsafe_probability=0.0)
    repeated = calculate_risk_score(
        [
            _make_violation("P001", "high", 0.95),
            _make_violation("P001", "high", 0.95),
        ],
        ml_unsafe_probability=0.0,
    )
    multiple = calculate_risk_score(
        [
            _make_violation("P001", "high", 0.95),
            _make_violation("P003", "high", 0.92),
            _make_violation("P004", "high", 0.91),
        ],
        ml_unsafe_probability=0.0,
    )
    assert repeated.risk_score > single.risk_score
    assert repeated.breakdown["repetition_penalty"] > 0
    assert multiple.risk_score > single.risk_score
    assert 0.0 <= multiple.risk_score <= 100.0


def test_invalid_risk_score_raises_value_error() -> None:
    with pytest.raises(ValueError):
        classify_severity(-0.01)
    with pytest.raises(ValueError):
        classify_severity(100.01)


def test_ml_none_fallback_keeps_deterministic_scoring_working() -> None:
    result = calculate_risk_score([_make_violation("P001", "high", 0.95)], ml_unsafe_probability=None)
    assert result.breakdown["ml_adjustment"] == 0.0
    assert result.risk_severity == "High"

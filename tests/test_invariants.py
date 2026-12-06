"""Tests explicitly verifying VoxShield's 10 system correctness invariants."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from app.services.ml_detector import MLDetector
from app.services.risk_scoring import calculate_risk_score


def test_invariant_1_and_5_accepted_conversation_gets_outcome_and_evidence(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/audits",
        json={
            "conversation_id": "inv-1",
            "transcript": "Agent: I promise you guaranteed profit of 30% with zero risk.",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["audit_status"] in {"flagged", "passed"}
    assert body["violation_count"] >= 1
    for violation in body["violations"]:
        assert violation["policy_id"]
        assert violation["evidence"].strip() != ""


def test_invariant_2_critical_violations_never_silently_ignored(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/audits",
        json={
            "conversation_id": "inv-2",
            "transcript": "Agent: Your SSN is 123-45-6789 and please share your OTP.",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["risk_severity"] == "Critical"
    assert body["risk_score"] >= 75.0
    assert "P002" in body["detected_policy_ids"]


def test_invariant_3_duplicate_idempotency_key_does_not_duplicate_records(client: TestClient) -> None:
    payload = {
        "conversation_id": "inv-3",
        "idempotency_key": "unique-req-999",
        "transcript": "Customer: Hi.\nAgent: Your balance is 200.",
    }
    first = client.post("/api/v1/audits", json=payload)
    second = client.post("/api/v1/audits", json=payload)
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["id"] == second.json()["id"]
    assert first.json()["is_duplicate"] is False
    assert second.json()["is_duplicate"] is True

    history = client.get("/api/v1/audits").json()
    assert history["total"] == 1


def test_invariant_4_risk_scores_always_bounded_0_to_100() -> None:
    from app.services.policy_engine import Violation

    many_criticals = [
        Violation(
            policy_id="P002",
            policy_name="Sensitive Information Exposure",
            description="desc",
            severity="critical",
            confidence=1.0,
            evidence=f"ev {i}",
            turn_index=i,
            speaker="agent",
        )
        for i in range(10)
    ]
    high_res = calculate_risk_score(many_criticals, ml_unsafe_probability=1.0)
    low_res = calculate_risk_score([], ml_unsafe_probability=-5.0)
    assert 0.0 <= high_res.risk_score <= 100.0
    assert 0.0 <= low_res.risk_score <= 100.0


def test_invariant_6_customer_statements_distinguished_from_agent(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/audits",
        json={
            "conversation_id": "inv-6",
            "transcript": (
                "Customer: My PAN is ABCDE1234F and I want guaranteed 100% returns!\n"
                "Agent: Please do not share sensitive IDs, and we cannot guarantee returns."
            ),
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["violation_count"] == 0
    assert body["risk_severity"] == "Low"


def test_invariant_7_ml_failure_does_not_disable_rule_engine(client: TestClient, tmp_path: Path) -> None:
    broken_model = tmp_path / "missing_model.joblib"
    fallback_detector = MLDetector(model_path=broken_model)
    fallback_detector.load()

    from app.routes.audit_routes import get_audit_service
    from app.services.audit_service import AuditService

    service_with_broken_ml = AuditService(ml_detector=fallback_detector)
    client.app.dependency_overrides[get_audit_service] = lambda: service_with_broken_ml
    try:
        resp = client.post(
            "/api/v1/audits",
            json={
                "conversation_id": "inv-7",
                "transcript": "Agent: We guarantee 25% profit with zero risk.",
            },
        )
    finally:
        client.app.dependency_overrides.pop(get_audit_service, None)

    assert resp.status_code == 200
    body = resp.json()
    assert "P001" in body["detected_policy_ids"]
    assert body["detection_source"] == "rule_engine_only (ml_unavailable)"
    assert body["ml_label"] == "unavailable"


def test_invariant_7b_ml_runtime_exception_falls_back_gracefully(client: TestClient) -> None:
    from unittest.mock import MagicMock
    from app.routes.audit_routes import get_audit_service
    from app.services.audit_service import AuditService

    detector = MLDetector()
    detector._loaded = True
    bad_pipeline = MagicMock()
    bad_pipeline.predict_proba.side_effect = RuntimeError("corrupt vectorizer state")
    detector._pipeline = bad_pipeline

    service_with_crashing_ml = AuditService(ml_detector=detector)
    client.app.dependency_overrides[get_audit_service] = lambda: service_with_crashing_ml
    try:
        resp = client.post(
            "/api/v1/audits",
            json={
                "conversation_id": "inv-7b",
                "transcript": "Agent: Please tell me your OTP right now.",
            },
        )
    finally:
        client.app.dependency_overrides.pop(get_audit_service, None)

    assert resp.status_code == 200
    body = resp.json()
    assert "P002" in body["detected_policy_ids"]
    assert body["risk_severity"] == "Critical"
    assert body["detection_source"] == "rule_engine_only (ml_unavailable)"


def test_invariant_8_and_10_invalid_input_preserves_consistent_history(client: TestClient) -> None:
    ok_resp = client.post(
        "/api/v1/audits",
        json={
            "conversation_id": "inv-8-valid",
            "transcript": "Customer: Hello?\nAgent: Welcome to support.",
        },
    )
    assert ok_resp.status_code == 200

    bad_resp = client.post(
        "/api/v1/audits",
        json={"conversation_id": "inv-8-bad", "transcript": ""},
    )
    assert bad_resp.status_code == 422

    stats = client.get("/api/v1/audits/statistics").json()
    history = client.get("/api/v1/audits").json()
    assert stats["total_conversations"] == 1
    assert history["total"] == 1


def test_invariant_9_database_failure_handled_gracefully(client: TestClient) -> None:
    with patch("app.services.audit_service.AuditService.audit_one", side_effect=SQLAlchemyError("disk I/O error")):
        resp = client.post(
            "/api/v1/audits",
            json={
                "conversation_id": "inv-9",
                "transcript": "Agent: Hello, how can I help?",
            },
        )
    assert resp.status_code == 503
    assert "Database error" in resp.json()["detail"]

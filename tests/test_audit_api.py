"""Integration tests for FastAPI REST endpoints and SQLite persistence."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["database"] == "connected"
    assert data["status"] in {"healthy", "degraded"}


def test_create_and_retrieve_audit_with_report(client: TestClient) -> None:
    payload = {
        "conversation_id": "conv-api-001",
        "idempotency_key": "idem-api-001",
        "transcript": (
            "Customer: Is this loan safe?\n"
            "Agent: Yes, I guarantee you 20% returns with zero risk."
        ),
    }
    create_resp = client.post("/api/v1/audits", json=payload)
    assert create_resp.status_code == 200
    created = create_resp.json()
    assert created["conversation_id"] == "conv-api-001"
    assert created["audit_status"] == "flagged"
    assert "P001" in created["detected_policy_ids"]
    assert 0.0 <= created["risk_score"] <= 100.0
    assert created["is_duplicate"] is False
    assert created["report"] is not None

    detail_resp = client.get(f"/api/v1/audits/{created['id']}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["id"] == created["id"]
    assert detail["report"]["audit_id"] == created["id"]


def test_batch_audit_and_pagination_and_statistics(client: TestClient) -> None:
    batch_payload = {
        "conversations": [
            {
                "conversation_id": "batch-1",
                "transcript": "Customer: Hi.\nAgent: Hello, your account balance is 500.",
            },
            {
                "conversation_id": "batch-2",
                "transcript": "Agent: Please tell me your OTP and CVV right now.",
            },
            {
                "conversation_id": "batch-3",
                "transcript": "",  # invalid item inside batch
            },
        ]
    }
    batch_resp = client.post("/api/v1/audits/batch", json=batch_payload)
    assert batch_resp.status_code == 200
    batch_data = batch_resp.json()
    assert batch_data["total_submitted"] == 3
    assert batch_data["successful_count"] == 2
    assert batch_data["failed_count"] == 1

    history_resp = client.get("/api/v1/audits?page=1&page_size=10")
    assert history_resp.status_code == 200
    history = history_resp.json()
    assert history["total"] == 2
    assert len(history["items"]) == 2

    filtered_resp = client.get("/api/v1/audits?severity=Critical")
    assert filtered_resp.status_code == 200
    assert filtered_resp.json()["total"] == 1

    stats_resp = client.get("/api/v1/audits/statistics")
    assert stats_resp.status_code == 200
    stats = stats_resp.json()
    assert stats["total_conversations"] == 2
    assert stats["flagged_conversations"] == 1
    assert stats["passed_conversations"] == 1
    assert stats["severity_distribution"]["Critical"] == 1
    assert stats["severity_distribution"]["Low"] == 1

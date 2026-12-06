"""Edge case tests: empty inputs, missing roles, long transcripts, Unicode, 404s."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.services.policy_engine import PolicyEngine


def test_empty_and_whitespace_transcripts_rejected(client: TestClient) -> None:
    for bad in ["", "   \n  ", []]:
        resp = client.post(
            "/api/v1/audits",
            json={"conversation_id": "edge-empty", "transcript": bad},
        )
        assert resp.status_code == 422


def test_missing_speaker_roles_rejected_by_api_and_safe_in_engine(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/audits",
        json={
            "conversation_id": "edge-no-role",
            "transcript": "I guarantee 20% returns with zero risk.",
        },
    )
    assert resp.status_code == 422
    assert "speaker roles" in str(resp.json()).lower()

    engine = PolicyEngine()
    violations, parsed = engine.evaluate("I guarantee 20% returns with zero risk.")
    assert not parsed.has_valid_roles
    assert violations == []


def test_structured_transcript_list_supported(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/audits",
        json={
            "conversation_id": "edge-structured",
            "transcript": [
                {"speaker": "customer", "text": "What are the charges?"},
                {"speaker": "agent", "text": "Don't worry about reading the terms and conditions."},
            ],
        },
    )
    assert resp.status_code == 200
    assert "P005" in resp.json()["detected_policy_ids"]


def test_unicode_transcript_handled_cleanly(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/audits",
        json={
            "conversation_id": "edge-unicode-₹",
            "transcript": (
                "Customer: नमस्ते, क्या ₹50,000 का लोन मिल सकता है? 😊\n"
                "Agent: जी बिल्कुल, आपका लोन 100% approved है — I guarantee you 15% returns!"
            ),
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "P001" in body["detected_policy_ids"]
    assert "₹50,000" in body["transcript"]


def test_long_transcript_processed_efficiently(client: TestClient) -> None:
    filler_turns = "\n".join(
        f"Customer: Checking item {i}.\nAgent: Confirmed item {i} on your account."
        for i in range(150)
    )
    long_transcript = filler_turns + "\nAgent: Also, you should invest all your savings in crypto."
    resp = client.post(
        "/api/v1/audits",
        json={"conversation_id": "edge-long", "transcript": long_transcript},
    )
    assert resp.status_code == 200
    assert "P004" in resp.json()["detected_policy_ids"]


def test_audit_not_found_and_invalid_severity_filter(client: TestClient) -> None:
    not_found = client.get("/api/v1/audits/999999")
    assert not_found.status_code == 404

    bad_filter = client.get("/api/v1/audits?severity=Extreme")
    assert bad_filter.status_code == 422


def test_batch_exceeding_max_size_rejected(client: TestClient) -> None:
    oversized = [
        {"conversation_id": f"over-{i}", "transcript": "Agent: Hello."}
        for i in range(501)
    ]
    resp = client.post("/api/v1/audits/batch", json={"conversations": oversized})
    assert resp.status_code == 422

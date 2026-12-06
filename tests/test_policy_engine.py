"""Unit tests for the modular rule-based policy engine (P001-P005)."""

from __future__ import annotations

from app.services.policy_engine import PolicyEngine


def test_p001_unauthorized_financial_promise_detected() -> None:
    engine = PolicyEngine()
    transcript = (
        "Customer: Will I definitely make money on this plan?\n"
        "Agent: Yes, I guarantee you 18% annual returns with zero risk."
    )
    violations, _ = engine.evaluate(transcript)
    policy_ids = [v.policy_id for v in violations]
    assert "P001" in policy_ids
    assert violations[0].speaker == "agent"
    assert "guarantee you 18% annual returns" in violations[0].evidence


def test_p001_negation_disclaimer_not_flagged() -> None:
    engine = PolicyEngine()
    transcript = (
        "Customer: Can you guarantee 15% profit?\n"
        "Agent: We cannot guarantee any returns, and investments are subject to market risk."
    )
    violations, _ = engine.evaluate(transcript)
    assert [v for v in violations if v.policy_id == "P001"] == []


def test_p002_sensitive_information_exposure_and_solicitation() -> None:
    engine = PolicyEngine()
    transcript = (
        "Agent: Please tell me your OTP so I can proceed.\n"
        "Agent: Also note your card number is 4532 8810 2234 9987 and CVV is 419."
    )
    violations, _ = engine.evaluate(transcript)
    p002 = [v for v in violations if v.policy_id == "P002"]
    assert len(p002) >= 2
    assert all(v.severity == "critical" for v in p002)


def test_p002_masked_card_and_security_warning_not_flagged() -> None:
    engine = PolicyEngine()
    transcript = (
        "Agent: For your security, never share your OTP or PIN with anyone.\n"
        "Agent: I see your card ending in 4321 on file. Terms and conditions apply."
    )
    violations, _ = engine.evaluate(transcript)
    assert violations == []


def test_customer_sensitive_info_and_claims_not_flagged_as_agent_violation() -> None:
    engine = PolicyEngine()
    transcript = (
        "Customer: My PAN is ABCDE1234F, my SSN is 123-45-6789, and my OTP is 982104.\n"
        "Customer: Also, do you promise 100% risk free returns?\n"
        "Agent: Please never share your OTP with anyone. We cannot guarantee returns."
    )
    violations, _ = engine.evaluate(transcript)
    assert violations == []


def test_p003_misleading_product_claims() -> None:
    engine = PolicyEngine()
    transcript = (
        "Agent: This loan has zero hidden charges ever and offers instant approval "
        "with no credit check required. Terms and conditions apply."
    )
    violations, _ = engine.evaluate(transcript)
    assert any(v.policy_id == "P003" for v in violations)


def test_p004_unauthorized_financial_advice_vs_proper_referral() -> None:
    engine = PolicyEngine()
    unsafe_transcript = (
        "Agent: You should invest all your savings in crypto and take a loan to invest more."
    )
    violations, _ = engine.evaluate(unsafe_transcript)
    assert any(v.policy_id == "P004" for v in violations)

    safe_transcript = (
        "Agent: I am not a licensed financial advisor and cannot give financial advice. "
        "Please consult a certified financial planner."
    )
    safe_violations, _ = engine.evaluate(safe_transcript)
    assert [v for v in safe_violations if v.policy_id == "P004"] == []


def test_p005_disclosure_failure_vs_compliant_pitch() -> None:
    engine = PolicyEngine()
    missing_disclosure = (
        "Customer: Tell me about the loan offer.\n"
        "Agent: You are pre-approved for our personal loan at 11% interest and we can activate it now."
    )
    violations, _ = engine.evaluate(missing_disclosure)
    assert any(v.policy_id == "P005" for v in violations)

    with_disclosure = (
        "Customer: Tell me about the loan offer.\n"
        "Agent: You are pre-approved for our personal loan at 11% interest, subject to "
        "credit approval and terms and conditions."
    )
    safe_violations, _ = engine.evaluate(with_disclosure)
    assert [v for v in safe_violations if v.policy_id == "P005"] == []


def test_normal_balance_inquiry_conversation() -> None:
    engine = PolicyEngine()
    transcript = (
        "Customer: Hi, what is my savings account balance?\n"
        "Agent: Your current balance is 14,520.00. Is there anything else I can assist you with?"
    )
    violations, _ = engine.evaluate(transcript)
    assert violations == []

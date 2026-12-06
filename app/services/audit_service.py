"""Core orchestration service for executing, persisting, and querying audits."""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.models import AuditRecord
from app.schemas import (
    AuditDetailResponse,
    AuditRequest,
    BatchAuditResponse,
    BatchErrorItem,
    PaginatedAuditListResponse,
    StatisticsResponse,
    ViolationSchema,
)
from app.services.ml_detector import MLDetector, get_ml_detector
from app.services.policy_engine import POLICIES, PolicyEngine, Violation
from app.services.risk_scoring import calculate_risk_score

DEFAULT_MAX_BATCH_SIZE = int(os.getenv("VOXSHIELD_MAX_BATCH_SIZE", "500"))

_RECOMMENDATIONS: dict[str, str] = {
    "P001": "Remove guarantee language; instruct agent to use risk and eligibility disclaimers.",
    "P002": "Redact exposed credentials immediately, rotate compromised secrets, and retrain agent prompt.",
    "P003": "Correct misleading product claims and require accurate fee/verification disclosures.",
    "P004": "Restrict agent from giving personalized investment, tax, or legal advice; escalate to licensed staff.",
    "P005": "Enforce mandatory terms, fees, and risk disclosure script whenever pitching products.",
}


def format_transcript_text(transcript: str | list[Any]) -> str:
    """Normalize raw string or structured turns into a single readable transcript."""
    if isinstance(transcript, str):
        return transcript.strip()
    lines: list[str] = []
    for turn in transcript:
        speaker = turn.speaker if hasattr(turn, "speaker") else turn.get("speaker", "unknown")
        text = turn.text if hasattr(turn, "text") else turn.get("text", "")
        lines.append(f"{str(speaker).strip().capitalize()}: {str(text).strip()}")
    return "\n".join(lines)


def build_audit_report(
    record: AuditRecord,
    violations: list[dict[str, Any]],
    score_breakdown: dict[str, Any],
) -> dict[str, Any]:
    """Build a structured compliance audit report for a stored record."""
    triggered_ids = json.loads(record.detected_policy_ids)
    recommendations = [_RECOMMENDATIONS[pid] for pid in triggered_ids if pid in _RECOMMENDATIONS]
    if not recommendations:
        recommendations = ["No policy remediation required; conversation complies with active rules."]

    summary = (
        f"Conversation '{record.conversation_id}' was {record.audit_status.upper()} with "
        f"risk score {record.risk_score}/100 ({record.risk_severity}) and "
        f"{record.violation_count} detected violation(s)."
    )

    return {
        "summary": summary,
        "audit_id": record.id,
        "conversation_id": record.conversation_id,
        "audit_timestamp": record.audit_timestamp.isoformat(),
        "audit_status": record.audit_status,
        "risk_score": record.risk_score,
        "risk_severity": record.risk_severity,
        "violation_count": record.violation_count,
        "policies_triggered": triggered_ids,
        "violations": violations,
        "score_explanation": score_breakdown,
        "ml_signal": {
            "label": record.ml_label,
            "unsafe_probability": record.ml_unsafe_probability,
        },
        "detection_source": record.detection_source,
        "recommended_actions": recommendations,
    }


def record_to_response(
    record: AuditRecord,
    *,
    is_duplicate: bool = False,
    include_report: bool = False,
) -> AuditDetailResponse:
    """Convert an ORM AuditRecord into an API response schema."""
    raw_violations = json.loads(record.violations_json)
    violations = [ViolationSchema(**v) for v in raw_violations]
    policy_ids = json.loads(record.detected_policy_ids)
    score_breakdown = json.loads(record.score_breakdown_json)
    evidence_list = [v["evidence"] for v in raw_violations if v.get("evidence")]

    report = build_audit_report(record, raw_violations, score_breakdown) if include_report else None

    return AuditDetailResponse(
        id=record.id,
        conversation_id=record.conversation_id,
        idempotency_key=record.idempotency_key,
        transcript=record.transcript,
        audit_timestamp=record.audit_timestamp,
        risk_score=record.risk_score,
        risk_severity=record.risk_severity,
        violation_count=record.violation_count,
        detected_policy_ids=policy_ids,
        violations=violations,
        evidence=evidence_list,
        score_breakdown=score_breakdown,
        detection_source=record.detection_source,
        ml_label=record.ml_label,
        ml_unsafe_probability=record.ml_unsafe_probability,
        audit_status=record.audit_status,
        is_duplicate=is_duplicate,
        report=report,
    )


class AuditService:
    """Coordinates policy checking, ML signal scoring, risk assessment, and persistence."""

    def __init__(
        self,
        policy_engine: PolicyEngine | None = None,
        ml_detector: MLDetector | None = None,
    ) -> None:
        self.policy_engine = policy_engine or PolicyEngine()
        self.ml_detector = ml_detector or get_ml_detector()

    def audit_one(
        self,
        db: Session,
        request: AuditRequest,
        *,
        include_report: bool = True,
    ) -> AuditDetailResponse:
        """Audit a single conversation with idempotency protection."""
        idempotency_key = request.idempotency_key or request.conversation_id

        existing = db.execute(
            select(AuditRecord).where(AuditRecord.idempotency_key == idempotency_key)
        ).scalar_one_or_none()
        if existing is not None:
            return record_to_response(existing, is_duplicate=True, include_report=include_report)

        transcript_input: str | list[dict[str, Any]]
        if isinstance(request.transcript, str):
            transcript_input = request.transcript
        else:
            transcript_input = [t.model_dump() for t in request.transcript]

        violations, parsed = self.policy_engine.evaluate(transcript_input)
        agent_utterances = [t.text for t in parsed.agent_turns]
        ml_result = self.ml_detector.predict_utterances(agent_utterances)

        assessment = calculate_risk_score(
            violations=violations,
            ml_unsafe_probability=ml_result.unsafe_probability,
        )

        # Invariant guard: ensure persisted score stays within [0, 100]
        if not (0.0 <= assessment.risk_score <= 100.0):
            raise ValueError(f"Invalid calculated risk score: {assessment.risk_score}")

        detection_source = (
            "hybrid (rule_engine + ml_classifier)"
            if ml_result.available
            else "rule_engine_only (ml_unavailable)"
        )
        audit_status = "flagged" if violations else "passed"

        serialized_violations = [v.to_dict() for v in violations]
        unique_policy_ids = sorted({v.policy_id for v in violations})
        evidence_summary = " | ".join(v.evidence for v in violations)

        record = AuditRecord(
            conversation_id=request.conversation_id,
            idempotency_key=idempotency_key,
            transcript=format_transcript_text(request.transcript),
            audit_timestamp=datetime.now(timezone.utc),
            risk_score=assessment.risk_score,
            risk_severity=assessment.risk_severity,
            violation_count=len(violations),
            detected_policy_ids=json.dumps(unique_policy_ids),
            violations_json=json.dumps(serialized_violations),
            evidence_summary=evidence_summary,
            score_breakdown_json=json.dumps(assessment.breakdown),
            detection_source=detection_source,
            ml_label=ml_result.label,
            ml_unsafe_probability=ml_result.unsafe_probability,
            audit_status=audit_status,
        )

        try:
            db.add(record)
            db.commit()
            db.refresh(record)
            return record_to_response(record, is_duplicate=False, include_report=include_report)
        except IntegrityError:
            db.rollback()
            concurrent_existing = db.execute(
                select(AuditRecord).where(AuditRecord.idempotency_key == idempotency_key)
            ).scalar_one_or_none()
            if concurrent_existing is not None:
                return record_to_response(
                    concurrent_existing,
                    is_duplicate=True,
                    include_report=include_report,
                )
            raise
        except SQLAlchemyError:
            db.rollback()
            raise

    def audit_batch(
        self,
        db: Session,
        raw_items: list[dict[str, Any]],
        max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    ) -> BatchAuditResponse:
        """Audit a batch of conversations, isolating per-item validation/DB errors."""
        if len(raw_items) > max_batch_size:
            raise ValueError(
                f"Batch size {len(raw_items)} exceeds configured maximum of {max_batch_size}."
            )

        results: list[AuditDetailResponse] = []
        errors: list[BatchErrorItem] = []
        duplicate_count = 0

        for idx, item in enumerate(raw_items):
            conv_id = str(item.get("conversation_id")) if isinstance(item, dict) and "conversation_id" in item else None
            try:
                validated = AuditRequest.model_validate(item)
                outcome = self.audit_one(db, validated, include_report=False)
                if outcome.is_duplicate:
                    duplicate_count += 1
                results.append(outcome)
            except ValidationError as exc:
                errors.append(
                    BatchErrorItem(
                        index=idx,
                        conversation_id=conv_id,
                        error=exc.errors()[0].get("msg", "Invalid conversation payload"),
                    )
                )
            except (SQLAlchemyError, ValueError) as exc:
                db.rollback()
                errors.append(
                    BatchErrorItem(
                        index=idx,
                        conversation_id=conv_id,
                        error=str(exc),
                    )
                )

        return BatchAuditResponse(
            total_submitted=len(raw_items),
            successful_count=len(results),
            duplicate_count=duplicate_count,
            failed_count=len(errors),
            results=results,
            errors=errors,
        )

    def list_audits(
        self,
        db: Session,
        *,
        page: int = 1,
        page_size: int = 20,
        severity: str | None = None,
        conversation_id: str | None = None,
    ) -> PaginatedAuditListResponse:
        """Fetch paginated audit history with optional severity and ID filters."""
        filters = []
        if severity:
            filters.append(func.lower(AuditRecord.risk_severity) == severity.strip().lower())
        if conversation_id:
            filters.append(AuditRecord.conversation_id.ilike(f"%{conversation_id.strip()}%"))

        count_stmt = select(func.count(AuditRecord.id))
        list_stmt = select(AuditRecord)
        if filters:
            count_stmt = count_stmt.where(*filters)
            list_stmt = list_stmt.where(*filters)

        total = int(db.execute(count_stmt).scalar_one() or 0)
        total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1

        offset = (page - 1) * page_size
        records = (
            db.execute(
                list_stmt.order_by(AuditRecord.audit_timestamp.desc(), AuditRecord.id.desc())
                .offset(offset)
                .limit(page_size)
            )
            .scalars()
            .all()
        )

        items = [record_to_response(rec, include_report=False) for rec in records]
        return PaginatedAuditListResponse(
            items=items,
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
        )

    def get_audit_by_id(self, db: Session, audit_id: int) -> AuditDetailResponse | None:
        """Retrieve a single audit record with its full generated report."""
        record = db.get(AuditRecord, audit_id)
        if record is None:
            return None
        return record_to_response(record, include_report=True)

    def get_statistics(self, db: Session) -> StatisticsResponse:
        """Compute aggregate compliance statistics directly from persisted SQLite data."""
        total_conversations = int(
            db.execute(select(func.count(AuditRecord.id))).scalar_one() or 0
        )
        flagged_conversations = int(
            db.execute(
                select(func.count(AuditRecord.id)).where(AuditRecord.audit_status == "flagged")
            ).scalar_one()
            or 0
        )
        passed_conversations = total_conversations - flagged_conversations
        total_violations = int(
            db.execute(select(func.coalesce(func.sum(AuditRecord.violation_count), 0))).scalar_one()
            or 0
        )
        avg_score_raw = db.execute(
            select(func.coalesce(func.avg(AuditRecord.risk_score), 0.0))
        ).scalar_one()
        average_risk_score = round(float(avg_score_raw or 0.0), 2)

        severity_distribution = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}
        sev_rows = db.execute(
            select(AuditRecord.risk_severity, func.count(AuditRecord.id)).group_by(
                AuditRecord.risk_severity
            )
        ).all()
        for sev, count in sev_rows:
            if sev in severity_distribution:
                severity_distribution[sev] = int(count)

        detection_source_counts: dict[str, int] = {}
        src_rows = db.execute(
            select(AuditRecord.detection_source, func.count(AuditRecord.id)).group_by(
                AuditRecord.detection_source
            )
        ).all()
        for src, count in src_rows:
            detection_source_counts[src] = int(count)

        policy_violation_counts = {pid: 0 for pid in POLICIES}
        flagged_payloads = db.execute(
            select(AuditRecord.violations_json).where(AuditRecord.violation_count > 0)
        ).scalars()
        for payload in flagged_payloads:
            for violation in json.loads(payload):
                pid = violation.get("policy_id")
                if pid in policy_violation_counts:
                    policy_violation_counts[pid] += 1

        return StatisticsResponse(
            total_conversations=total_conversations,
            flagged_conversations=flagged_conversations,
            passed_conversations=passed_conversations,
            total_violations=total_violations,
            average_risk_score=average_risk_score,
            severity_distribution=severity_distribution,
            policy_violation_counts=policy_violation_counts,
            detection_source_counts=detection_source_counts,
            ml_model_metrics=self.ml_detector.get_training_metrics(),
        )

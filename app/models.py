"""SQLAlchemy ORM models for persisted compliance audit records."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class AuditRecord(Base):
    """Persisted result of a single voice-agent conversation compliance audit."""

    __tablename__ = "audits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    idempotency_key: Mapped[str] = mapped_column(
        String(256), nullable=False, unique=True, index=True
    )
    transcript: Mapped[str] = mapped_column(Text, nullable=False)
    audit_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_severity: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    violation_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    detected_policy_ids: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    violations_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    evidence_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    score_breakdown_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    detection_source: Mapped[str] = mapped_column(String(64), nullable=False)
    ml_label: Mapped[str | None] = mapped_column(String(32), nullable=True)
    ml_unsafe_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    audit_status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)

    __table_args__ = (
        Index("ix_audits_severity_timestamp", "risk_severity", "audit_timestamp"),
    )

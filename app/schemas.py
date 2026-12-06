"""Pydantic request and response schemas for VoxShield REST APIs."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from app.services.policy_engine import parse_transcript


class TranscriptTurnInput(BaseModel):
    """Structured single turn in a conversation transcript."""

    speaker: str = Field(..., min_length=1, max_length=32, description="Speaker role: agent or customer")
    text: str = Field(..., min_length=1, max_length=10000, description="Spoken utterance text")

    @field_validator("speaker", "text")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace only.")
        return cleaned


class AuditRequest(BaseModel):
    """Request payload for auditing a single voice-agent conversation."""

    conversation_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Unique or tracking identifier for the conversation.",
    )
    transcript: str | list[TranscriptTurnInput] = Field(
        ...,
        description="Raw 'Agent: ...\\nCustomer: ...' transcript or list of structured turns.",
    )
    idempotency_key: str | None = Field(
        default=None,
        max_length=256,
        description="Optional idempotency key to prevent duplicate audit records on retries.",
    )

    @field_validator("conversation_id")
    @classmethod
    def _validate_conversation_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("conversation_id cannot be empty or whitespace.")
        return cleaned

    @field_validator("idempotency_key")
    @classmethod
    def _validate_idempotency_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def _validate_transcript_content(self) -> AuditRequest:
        if isinstance(self.transcript, str):
            raw: str | list[dict[str, Any]] = self.transcript
        else:
            raw = [t.model_dump() for t in self.transcript]

        parsed = parse_transcript(raw)
        if parsed.is_empty:
            raise ValueError("Transcript cannot be empty.")
        if not parsed.has_valid_roles:
            raise ValueError(
                "Missing recognizable speaker roles. Prefix turns with 'Agent:' or 'Customer:' "
                "or provide structured turns with valid speaker roles."
            )
        return self


class BatchAuditRequest(BaseModel):
    """Request payload for auditing multiple conversations in one request."""

    conversations: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        description="List of conversation audit payloads.",
    )


class ViolationSchema(BaseModel):
    """Serialized compliance policy violation with extracted evidence."""

    policy_id: str
    policy_name: str
    description: str
    severity: str
    confidence: float
    evidence: str
    turn_index: int | None = None
    speaker: str
    detection_source: str


class AuditDetailResponse(BaseModel):
    """Complete compliance audit result and explainable breakdown."""

    id: int
    conversation_id: str
    idempotency_key: str
    transcript: str
    audit_timestamp: datetime
    risk_score: float = Field(..., ge=0.0, le=100.0)
    risk_severity: str
    violation_count: int = Field(..., ge=0)
    detected_policy_ids: list[str]
    violations: list[ViolationSchema]
    evidence: list[str]
    score_breakdown: dict[str, Any]
    detection_source: str
    ml_label: str | None = None
    ml_unsafe_probability: float | None = None
    audit_status: str
    is_duplicate: bool = False
    report: dict[str, Any] | None = None


class BatchErrorItem(BaseModel):
    """Validation or processing error for a single item inside a batch."""

    index: int
    conversation_id: str | None = None
    error: str


class BatchAuditResponse(BaseModel):
    """Summary and per-conversation results for a batch audit request."""

    total_submitted: int
    successful_count: int
    duplicate_count: int
    failed_count: int
    results: list[AuditDetailResponse]
    errors: list[BatchErrorItem]


class PaginatedAuditListResponse(BaseModel):
    """Paginated audit history response."""

    items: list[AuditDetailResponse]
    total: int
    page: int
    page_size: int
    total_pages: int


class StatisticsResponse(BaseModel):
    """Aggregated compliance statistics across all stored audits."""

    total_conversations: int
    flagged_conversations: int
    passed_conversations: int
    total_violations: int
    average_risk_score: float
    severity_distribution: dict[str, int]
    policy_violation_counts: dict[str, int]
    detection_source_counts: dict[str, int]
    ml_model_metrics: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    """Service health status response."""

    status: str
    database: str
    ml_model: str
    version: str

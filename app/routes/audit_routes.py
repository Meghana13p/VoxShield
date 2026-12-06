"""FastAPI routes for VoxShield compliance auditing, history, stats, and health."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import (
    AuditDetailResponse,
    AuditRequest,
    BatchAuditRequest,
    BatchAuditResponse,
    HealthResponse,
    PaginatedAuditListResponse,
    StatisticsResponse,
)
from app.services.audit_service import AuditService
from app.services.ml_detector import get_ml_detector

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["VoxShield Audits"])

_audit_service = AuditService()


def get_audit_service() -> AuditService:
    """Dependency returning the shared AuditService instance."""
    return _audit_service


@router.get("/health", response_model=HealthResponse, summary="Health check")
def health_check(db: Session = Depends(get_db)) -> HealthResponse | JSONResponse:
    """Check database connectivity and ML classifier readiness."""
    ml_detector = get_ml_detector()
    ml_status = "loaded" if ml_detector._pipeline is not None else "unavailable"

    try:
        db.execute(text("SELECT 1"))
        db_status = "connected"
    except SQLAlchemyError as exc:
        logger.exception("Database health check failed: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "degraded",
                "database": "error",
                "ml_model": ml_status,
                "version": "1.0.0",
            },
        )

    overall_status = "healthy" if ml_status == "loaded" else "degraded"
    return HealthResponse(
        status=overall_status,
        database=db_status,
        ml_model=ml_status,
        version="1.0.0",
    )


@router.post("/audits", response_model=AuditDetailResponse, summary="Audit one conversation")
def create_audit(
    payload: AuditRequest,
    db: Session = Depends(get_db),
    service: AuditService = Depends(get_audit_service),
) -> AuditDetailResponse:
    """Audit a single voice-agent conversation transcript and persist the result."""
    try:
        return service.audit_one(db, payload, include_report=True)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except SQLAlchemyError as exc:
        logger.exception("Database error while creating audit: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database error while saving audit record.",
        ) from exc


@router.post("/audits/batch", response_model=BatchAuditResponse, summary="Audit multiple conversations")
def create_batch_audit(
    payload: BatchAuditRequest,
    db: Session = Depends(get_db),
    service: AuditService = Depends(get_audit_service),
) -> BatchAuditResponse:
    """Audit a batch of conversations and return aggregated results plus per-item errors."""
    try:
        return service.audit_batch(db, payload.conversations)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except SQLAlchemyError as exc:
        logger.exception("Database error during batch audit: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database error while processing batch audit.",
        ) from exc


@router.get("/audits/statistics", response_model=StatisticsResponse, summary="Audit statistics")
def get_audit_statistics(
    db: Session = Depends(get_db),
    service: AuditService = Depends(get_audit_service),
) -> StatisticsResponse:
    """Return total audited conversations, violation counts, and severity distribution."""
    try:
        return service.get_statistics(db)
    except SQLAlchemyError as exc:
        logger.exception("Database error while fetching statistics: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database error while fetching audit statistics.",
        ) from exc


@router.get("/audits", response_model=PaginatedAuditListResponse, summary="List audit history")
def list_audits(
    page: int = Query(default=1, ge=1, description="1-based page number"),
    page_size: int = Query(default=20, ge=1, le=200, description="Items per page"),
    severity: str | None = Query(default=None, description="Filter by severity: Low, Medium, High, Critical"),
    conversation_id: str | None = Query(default=None, description="Search by conversation_id"),
    db: Session = Depends(get_db),
    service: AuditService = Depends(get_audit_service),
) -> PaginatedAuditListResponse:
    """Retrieve paginated audit history with optional severity and conversation ID filters."""
    if severity is not None and severity.strip().lower() not in {"low", "medium", "high", "critical"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="severity filter must be one of: Low, Medium, High, Critical.",
        )
    try:
        return service.list_audits(
            db,
            page=page,
            page_size=page_size,
            severity=severity,
            conversation_id=conversation_id,
        )
    except SQLAlchemyError as exc:
        logger.exception("Database error while listing audits: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database error while querying audit history.",
        ) from exc


@router.get("/audits/{audit_id}", response_model=AuditDetailResponse, summary="Get detailed audit result")
def get_audit_detail(
    audit_id: int,
    db: Session = Depends(get_db),
    service: AuditService = Depends(get_audit_service),
) -> AuditDetailResponse:
    """Retrieve a single persisted audit record and its full compliance report."""
    try:
        audit = service.get_audit_by_id(db, audit_id)
    except SQLAlchemyError as exc:
        logger.exception("Database error while fetching audit %s: %s", audit_id, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database error while retrieving audit detail.",
        ) from exc

    if audit is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Audit record with id={audit_id} not found.",
        )
    return audit

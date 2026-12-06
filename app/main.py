"""FastAPI application entrypoint for VoxShield."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.database import init_db
from app.routes.audit_routes import router as audit_router
from app.services.ml_detector import get_ml_detector


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite schema and load the ML classifier once on startup."""
    init_db()
    get_ml_detector()
    yield


app = FastAPI(
    title="VoxShield – AI Voice Agent Safety & Compliance API",
    description=(
        "Hybrid rule-based + scikit-learn compliance auditing service for autonomous "
        "voice-agent conversation transcripts (Policies P001–P005)."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.include_router(audit_router)

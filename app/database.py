"""SQLAlchemy database engine, session management, and SQLite configuration."""

from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "voxshield.db"


def get_database_url() -> str:
    """Resolve the database URL from environment or default local SQLite file."""
    return os.getenv("VOXSHIELD_DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH.as_posix()}")


def _ensure_sqlite_dir(database_url: str) -> None:
    if database_url.startswith("sqlite:///") and not database_url.endswith(":memory:"):
        raw_path = database_url.removeprefix("sqlite:///")
        db_file = Path(raw_path)
        db_file.parent.mkdir(parents=True, exist_ok=True)


class Base(DeclarativeBase):
    """Declarative base class for SQLAlchemy ORM models."""


def build_engine(database_url: str | None = None):
    """Create a configured SQLAlchemy engine with SQLite WAL optimizations."""
    url = database_url or get_database_url()
    _ensure_sqlite_dir(url)

    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=connect_args, pool_pre_ping=True)

    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.close()

    return engine


engine = build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db(target_engine=None) -> None:
    """Create all database tables and indexes if they do not already exist."""
    from app import models  # noqa: F401 - ensures ORM models are registered on Base

    Base.metadata.create_all(bind=target_engine or engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

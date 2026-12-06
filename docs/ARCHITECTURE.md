# VoxShield Architecture

## 1. System Overview

VoxShield is a modular compliance auditing platform for autonomous AI voice agents. It separates deterministic policy enforcement from supplementary statistical risk signals and persists every audit outcome in SQLite with idempotency guarantees.

```
+-----------------------+         HTTP / JSON          +---------------------------------+
|  Streamlit Dashboard  | <--------------------------> |        FastAPI Backend          |
|  (dashboard/app.py)   |                              |         (app/main.py)           |
+-----------------------+                              +---------------------------------+
                                                                        |
                                                                        v
                                                       +---------------------------------+
                                                       |          AuditService           |
                                                       | (app/services/audit_service.py) |
                                                       +---------------------------------+
                                                          /             |              \
                                                         v              v               v
                                            +----------------+  +---------------+  +---------------+
                                            |  PolicyEngine  |  |  MLDetector   |  |  RiskScoring  |
                                            | (P001 - P005)  |  | (TF-IDF + LR) |  |  (0..100 +    |
                                            |  Deterministic |  |  Optional     |  |  Severity)    |
                                            +----------------+  +---------------+  +---------------+
                                                                        |
                                                                        v
                                                       +---------------------------------+
                                                       |   SQLite + SQLAlchemy (WAL)     |
                                                       |       (data/voxshield.db)       |
                                                       +---------------------------------+
```

## 2. Core Components

- **Transcript Parser & Policy Engine (`app/services/policy_engine.py`)**:
  - Parses raw multi-line transcripts (`Agent:` / `Customer:`) or structured turn lists.
  - Strictly isolates `agent` turns from `customer` turns so customer PII or risky requests never trigger agent violations.
  - Evaluates pre-compiled regular expressions, Luhn card validation, negation guards, and cross-turn disclosure context (`P001`–`P005`).
- **Supplementary ML Classifier (`app/services/ml_detector.py`, `ml/train_model.py`)**:
  - Uses a scikit-learn `TfidfVectorizer` + `LogisticRegression` pipeline trained on synthetic labeled utterances (`ml/training_data.csv`).
  - Loaded once via `get_ml_detector()` at application startup.
  - Wrapped in defensive fallback logic so missing artifacts or inference errors gracefully degrade to `rule_engine_only (ml_unavailable)`.
- **Explainable Risk Scoring (`app/services/risk_scoring.py`)**:
  - Combines severity weights (`low=15`, `medium=32`, `high=55`, `critical=80`), confidence, multi-violation diminishing weight (`0.35`), repetition penalty (`+8.0` per repeated policy), supplementary ML score, and a Critical Invariant Floor (`>= 75.0` whenever any critical violation exists).
  - Clamps all scores to `[0, 100]` and maps them to `Low` (0–24), `Medium` (25–49), `High` (50–74), and `Critical` (75–100).
- **Persistence Layer (`app/database.py`, `app/models.py`)**:
  - SQLite with `PRAGMA journal_mode=WAL` and `PRAGMA synchronous=NORMAL`.
  - Indexed columns: `conversation_id`, `idempotency_key` (unique), `audit_timestamp`, `risk_severity`, `audit_status`, plus composite index `(risk_severity, audit_timestamp)`.

## 3. Scaling Toward 100,000+ Daily Calls

100,000 calls/day equals ~1.16 calls/sec average, or ~5–15 calls/sec at peak hours. VoxShield's current single-node design supports:
- Pre-compiled regexes and singleton model loading (zero per-request model deserialization).
- Batch ingestion (`POST /api/v1/audits/batch`) with configurable `VOXSHIELD_MAX_BATCH_SIZE`.
- Paginated history queries and indexed SQLite aggregations.

To scale 10x (~1,000,000 calls/day):
1. Swap SQLite for PostgreSQL via `VOXSHIELD_DATABASE_URL` to remove SQLite's single-writer lock under concurrent writes.
2. Run multiple stateless FastAPI worker processes (`uvicorn --workers 4`) behind a load balancer.
3. Offload high-volume batch transcript ingestion to an async worker queue while preserving the same `idempotency_key` unique constraint.

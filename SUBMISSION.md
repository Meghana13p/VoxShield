Submission Header: Problem 4 – AI Voice Agent Safety & Invariant Verification

Candidate Name: [PLACEHOLDER]
Institution & Roll Identifier: [PLACEHOLDER]
GitHub Repository Link: [PLACEHOLDER]
Target Commit Hash: [PLACEHOLDER]

## 1. Problem Definition
Autonomous AI voice agents handling financial workflows at 100,000 daily calls risk unauthorized return guarantees, credential leaks, misleading claims, unlicensed advice, and missing disclosures. VoxShield provides a deterministic, auditable compliance pipeline that evaluates transcripts, enforces correctness invariants, scores risk transparently, and persists audit records locally without external LLM APIs.

## 2. Solution Approach with Use Case
When a lending agent pitches a loan and promises "18% guaranteed returns with zero risk" or solicits an OTP, VoxShield parses speaker turns (`Agent:` vs. `Customer:`), evaluates policies `P001`–`P005` strictly on agent speech, adds a supplementary scikit-learn TF-IDF + Logistic Regression signal, computes a `0–100` risk score, and persists exact sentence evidence in SQLite.

## 3. User Interface Design
The Streamlit dashboard (`dashboard/app.py`) connects directly to the FastAPI REST API (`VOXSHIELD_API_URL`) with four real-data sections:
- **Overview**: KPI cards (total audits, violations, flagged calls, average score), severity counts (`Critical`/`High`/`Medium`/`Low`), an Apache ECharts policy violation bar chart, and recent audit records.
- **New Audit**: Transcript submission form with preset test scenarios, live risk score/severity output, evidence cards, score formula breakdown, and downloadable JSON compliance reports.
- **Audit History**: Paginated table with conversation ID search, severity filtering, and full detail/report inspection.
- **Statistics**: Policy and severity distributions, detection-source breakdown, and held-out ML evaluation metrics.

## 4. System Architecture & Technical Approach
VoxShield uses a layered Python 3.11 architecture:
- **API Layer (`app/routes/audit_routes.py`)**: FastAPI endpoints (`POST /api/v1/audits`, `POST /api/v1/audits/batch`, `GET /api/v1/audits`, `GET /api/v1/audits/{id}`, `GET /api/v1/audits/statistics`, `GET /api/v1/health`) with Pydantic v2 validation and Swagger docs (`/docs`).
- **Policy Engine (`app/services/policy_engine.py`)**: Pre-compiled regexes, Luhn card-number checksums, contextual negation/disclaimer guards, and cross-turn `P005` disclosure checking.
- **Supplementary ML (`app/services/ml_detector.py`, `ml/train_model.py`)**: Singleton-loaded `TfidfVectorizer + LogisticRegression` trained with a stratified 75/25 split (no train/test leakage) on 100 synthetic samples (`0.76` accuracy, `0.7692` F1, `0.7692` ROC-AUC on 25 held-out samples).
- **Risk Scoring (`app/services/risk_scoring.py`)**: Explainable formula combining severity weights (`low=15`, `medium=32`, `high=55`, `critical=80`), confidence, `0.35` multi-violation weight, `+8.0` repetition penalty, corroborating ML adjustment, and a `>=75` Critical Invariant Floor.
- **Persistence (`app/database.py`, `app/models.py`)**: SQLite in WAL mode with indexes on `conversation_id`, unique `idempotency_key`, `audit_timestamp`, `risk_severity`, and `audit_status`.

## 5. Invariants, Concurrency & Edge Conditions
All 10 system invariants are enforced in code and verified by 35 passing Pytest tests (`0.77s`):
1. Every accepted conversation produces a persisted `passed`/`flagged` outcome.
2. Critical (`P002`) violations enforce a `>=75` score floor so they are never downgraded.
3. Duplicate `idempotency_key` submissions (and concurrent `IntegrityError` races) return the original record (`is_duplicate=True`) without creating duplicates.
4. Risk scores are clamped and validated within `[0, 100]`.
5. Every violation records `policy_id` and exact extracted evidence.
6. Customer utterances containing PAN/OTP/guarantees never trigger agent violations.
7. Missing/failing ML models degrade gracefully to `rule_engine_only (ml_unavailable)`.
8. Empty transcripts, missing speaker roles, and invalid inputs return HTTP 422 without corrupting history.
9. SQLAlchemy errors trigger rollback and clean HTTP 503 responses.
10. Batch processing isolates per-item validation errors and enforces `VOXSHIELD_MAX_BATCH_SIZE`.

## 6. Empirical Benchmarks & Performance Metrics
Measured locally via `scripts/benchmark.py` (Windows 10/11 `Windows-10-10.0.26300-SP0`, Python 3.11.16, 8 CPUs, temp SQLite WAL, 500 synthetic conversations per mode):
- **Single Concurrent (`workers=4`)**: 500 processed, 500 succeeded, 0 failed; avg `24.985 ms`, P50 `22.24 ms`, P95 `44.747 ms`, P99 `64.987 ms`; throughput `159.17 conv/s`.
- **Batch (`batch_size=50`)**: 500 processed, 500 succeeded, 0 failed; avg `127.874 ms/batch`, P50 `120.533 ms`, P95 `154.921 ms`, P99 `155.375 ms`; throughput `389.53 conv/s`.
These are local synthetic benchmarks, not verified 100k production calls; 100k daily calls averages `~1.16 conv/s`.

## 7. Trade-Off Analysis & Scalability Limits
- **Rules + Small ML vs. Hosted LLMs**: Deterministic rules + TF-IDF eliminate API latency/cost and guarantee explainability, at the cost of potential false negatives on novel paraphrasing.
- **SQLite WAL vs. PostgreSQL**: SQLite enables zero-setup execution and fast reads, but its single-writer lock limits multi-node concurrent writes. Scaling 10x (~1M calls/day) requires switching `VOXSHIELD_DATABASE_URL` to PostgreSQL, running multi-worker Uvicorn behind a load balancer, and queuing batch ingestion asynchronously.

## 8. AI Assistance Audit Log
- **Tools Used**: Antigravity coding assistant for scaffolding, policy pattern drafting, test generation, and documentation.
- **Observed Bug & Resolution**: During Pytest execution, `tests/test_edge_cases.py::test_structured_transcript_list_supported` failed because the initial `_P005_DISMISSAL_RE` pattern (`worry\s+about|read|check` immediately before `terms`) missed the gerund phrase `"Don't worry about reading the terms and conditions."`. Expanding the regex to allow optional gerunds (`reading|checking|reviewing`) fixed the failure and passed all 35 tests. Additionally, FastAPI's deprecated `HTTP_422_UNPROCESSABLE_ENTITY` warning was caught in test output and updated to `HTTP_422_UNPROCESSABLE_CONTENT`.

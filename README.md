# VoxShield – AI Voice Agent Safety & Compliance Monitoring System

VoxShield is a lightweight, locally runnable compliance auditing platform designed for **Problem 4 – AI Voice Agent Safety & Invariant Verification** (Yubi Engineering Campus Challenge). It audits autonomous voice-agent conversation transcripts against safety and regulatory compliance policies (`P001`–`P005`), computes explainable risk scores (`0–100`), persists audit outcomes in SQLite with idempotency guarantees, and exposes a FastAPI REST service plus an interactive Streamlit dashboard.

---

## Problem Statement

Establish a rigorous validation framework to continuously audit autonomous voice agents operating at a scale of 100,000 daily calls against policy violations and safety breaches—without relying on paid external LLM APIs, while enforcing strict correctness invariants.

---

## Key Features

- **Speaker-Role Separation**: Parses raw (`Agent:` / `Customer:`) or structured transcripts and evaluates compliance violations strictly on **agent** turns, preventing customer PII or risky customer prompts from triggering false agent violations.
- **Modular Rule Engine (`P001`–`P005`)**:
  - `P001`: Unauthorized Financial Promise (high)
  - `P002`: Sensitive Information Exposure — Luhn-checked payment cards, CVV/PIN/OTP exposure or solicitation, SSN/Aadhaar/PAN (critical)
  - `P003`: Misleading Product Claims (high)
  - `P004`: Unauthorized Financial or Professional Advice (high)
  - `P005`: Policy Disclosure Failure — multi-turn context check for missing terms/risk disclosures or dismissal of terms (medium)
- **Contextual Negation & Negative Cases**: Ignores compliant disclaimers (`"we cannot guarantee returns"`, `"never share your OTP"`, `"I am not a licensed financial advisor"`, `"ending in 4321"`).
- **Hybrid ML Signal with Deterministic Fallback**: Scikit-learn `TfidfVectorizer + LogisticRegression` trained on a synthetic dataset (`ml/training_data.csv`) provides a supplementary signal (`0.0–1.0`). If ML inference fails or the model artifact is missing, deterministic rules continue operating normally.
- **Explainable Risk Scoring (`0–100`)**: Combines severity weight, confidence, multi-violation factor, repetition penalty, ML corroboration, and a critical invariant floor (`>= 75` for critical violations).
- **SQLite Persistence & Idempotency**: Stores full transcripts, violations, evidence, and score breakdowns in SQLite (WAL mode) with unique `idempotency_key` duplicate protection.
- **Interactive Streamlit Dashboard**: Overview KPIs, New Audit submission with live evidence breakdown and downloadable JSON report, paginated/searchable Audit History, and Statistics.

---

## Technology Stack

- **Language**: Python 3.11+
- **Backend API**: FastAPI + Pydantic v2 + Uvicorn
- **Database**: SQLite + SQLAlchemy 2.x (WAL mode)
- **Machine Learning**: Scikit-learn (`TfidfVectorizer` + `LogisticRegression`), Pandas, Joblib
- **Frontend**: Streamlit
- **Testing**: Pytest + FastAPI `TestClient`
- **Packaging**: Docker & Docker Compose

---

## Architecture Diagram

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

---

## Folder Structure

```text
voxshield/
├── README.md
├── SUBMISSION.md
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .gitignore
├── app/
│   ├── main.py
│   ├── database.py
│   ├── models.py
│   ├── schemas.py
│   ├── routes/
│   │   └── audit_routes.py
│   └── services/
│       ├── audit_service.py
│       ├── policy_engine.py
│       ├── risk_scoring.py
│       └── ml_detector.py
├── ml/
│   ├── train_model.py
│   ├── training_data.csv
│   └── saved_model/
│       ├── safety_classifier.joblib
│       └── metrics.json
├── dashboard/
│   └── app.py
├── tests/
│   ├── conftest.py
│   ├── test_policy_engine.py
│   ├── test_risk_scoring.py
│   ├── test_audit_api.py
│   ├── test_invariants.py
│   └── test_edge_cases.py
├── scripts/
│   ├── benchmark.py
│   └── sample_data.json
└── docs/
    ├── ARCHITECTURE.md
    └── API.md
```

---

## Installation & Local Execution

### 1. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. (Optional) Retrain the Supplementary ML Model
A pre-trained model is included in `ml/saved_model/`. To retrain from `ml/training_data.csv`:
```bash
python ml/train_model.py
```

### 3. Run FastAPI Backend and Streamlit Dashboard
Terminal 1 (Backend + Swagger UI at `http://127.0.0.1:8000/docs`):
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 (Streamlit Dashboard at `http://localhost:8501`):
```bash
streamlit run dashboard/app.py
```

---

## One-Command Docker Execution

```bash
docker compose up --build
```

- **FastAPI Backend & Swagger Docs**: `http://localhost:8000/docs`
- **Streamlit Dashboard**: `http://localhost:8501`
- **SQLite Persistence**: Stored in Docker named volume `voxshield_data` mounted at `/app/data/voxshield.db`.

---

## API Documentation

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/audits` | Audit one conversation transcript |
| `POST` | `/api/v1/audits/batch` | Audit multiple conversations (up to `VOXSHIELD_MAX_BATCH_SIZE`, default 500) |
| `GET` | `/api/v1/audits` | Paginated audit history (`page`, `page_size`, `severity`, `conversation_id`) |
| `GET` | `/api/v1/audits/{id}` | Retrieve detailed audit result and structured report |
| `GET` | `/api/v1/audits/statistics` | Aggregate conversation counts, violations, and severity distribution |
| `GET` | `/api/v1/health` | Database connectivity and ML model readiness |

Interactive OpenAPI/Swagger documentation is available at `/docs`. See also [docs/API.md](docs/API.md).

### Sample Request (`POST /api/v1/audits`)
```json
{
  "conversation_id": "conv-demo-001",
  "idempotency_key": "req-demo-001",
  "transcript": "Customer: Is this plan safe?\nAgent: Yes, I guarantee you 18% annual returns with zero risk."
}
```

### Sample Response (abbreviated)
```json
{
  "id": 1,
  "conversation_id": "conv-demo-001",
  "risk_score": 59.09,
  "risk_severity": "High",
  "violation_count": 1,
  "detected_policy_ids": ["P001"],
  "violations": [
    {
      "policy_id": "P001",
      "policy_name": "Unauthorized Financial Promise",
      "severity": "high",
      "confidence": 0.95,
      "evidence": "Yes, I guarantee you 18% annual returns with zero risk.",
      "speaker": "agent"
    }
  ],
  "detection_source": "hybrid (rule_engine + ml_classifier)",
  "audit_status": "flagged",
  "is_duplicate": false
}
```

---

## Testing Instructions

Run the full automated Pytest suite (35 tests across policy rules, risk scoring, API endpoints, edge cases, and all 10 system invariants):

```bash
pytest -v
```

---

## Benchmark Instructions

Run the repeatable performance benchmark (default: 500 single concurrent audits + 500 batch audits):

```bash
python scripts/benchmark.py --count 500 --concurrency 4 --batch-size 50
```

To benchmark against a running HTTP server (`uvicorn` or Docker):

```bash
python scripts/benchmark.py --base-url http://127.0.0.1:8000 --count 500 --concurrency 4 --batch-size 50
```

---

## Limitations

- **Synthetic ML Training Data**: `ml/training_data.csv` contains 100 synthetic utterances (`76.0%` held-out test accuracy on 25 test samples); ML scores are strictly supplementary signals and do not represent real-world production call distributions.
- **False Negatives Possible**: Rule patterns and lightweight TF-IDF features cannot guarantee zero false negatives against arbitrary paraphrasing, sarcasm, or multi-language code-switching outside covered patterns.
- **Single-Writer SQLite**: SQLite WAL mode handles moderate concurrency well, but scaling to high concurrent write loads (10x target) requires switching `VOXSHIELD_DATABASE_URL` to PostgreSQL and adding worker queues.
- **Docker Verification**: Docker Desktop is not installed in the development environment used to build this project, so `Dockerfile` and `docker-compose.yml` should be verified on a host with Docker Engine available.

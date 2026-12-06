# VoxShield REST API Reference

Base URL: `http://127.0.0.1:8000`
Interactive Swagger UI: `http://127.0.0.1:8000/docs`

## Endpoints

### 1. `GET /api/v1/health`
Returns service health, SQLite connectivity, and ML model readiness.

### 2. `POST /api/v1/audits`
Audits a single conversation transcript with idempotency protection.

**Request Body:**
```json
{
  "conversation_id": "conv-1001",
  "idempotency_key": "req-1001",
  "transcript": "Customer: Is this safe?\nAgent: Yes, I guarantee 18% returns with zero risk."
}
```
Also accepts `transcript` as a list of `{"speaker": "agent" | "customer", "text": "..."}` objects.

### 3. `POST /api/v1/audits/batch`
Audits multiple conversations in one call (`conversations` list up to `VOXSHIELD_MAX_BATCH_SIZE`, default 500), isolating per-item validation errors.

### 4. `GET /api/v1/audits`
Paginated audit history ordered newest first.
- Query parameters: `page` (default `1`), `page_size` (default `20`, max `200`), `severity` (`Low` | `Medium` | `High` | `Critical`), `conversation_id` (substring match).

### 5. `GET /api/v1/audits/statistics`
Returns aggregated counts: `total_conversations`, `flagged_conversations`, `passed_conversations`, `total_violations`, `average_risk_score`, `severity_distribution`, `policy_violation_counts`, `detection_source_counts`, and `ml_model_metrics`.

### 6. `GET /api/v1/audits/{id}`
Retrieves the complete audit record and structured compliance `report` for audit `id`.

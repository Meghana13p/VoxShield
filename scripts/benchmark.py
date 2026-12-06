"""Repeatable performance benchmark for VoxShield.

Measures single-audit concurrent latency/throughput and batch-audit throughput
against the FastAPI + SQLite + hybrid ML/rule-engine stack.

Usage:
    python scripts/benchmark.py --count 500 --concurrency 4 --batch-size 50
    python scripts/benchmark.py --base-url http://127.0.0.1:8000 --count 500
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SAMPLE_DATA_PATH = PROJECT_ROOT / "scripts" / "sample_data.json"


def percentile(sorted_values: list[float], pct: float) -> float:
    """Compute percentile (0..100) from a pre-sorted list of latencies in ms."""
    if not sorted_values:
        return 0.0
    k = (len(sorted_values) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_values[int(k)]
    return sorted_values[f] + (sorted_values[c] - sorted_values[f]) * (k - f)


def build_workload(count: int, prefix: str) -> list[dict[str, Any]]:
    """Build a deterministic repeatable workload from sample_data.json."""
    templates = json.loads(SAMPLE_DATA_PATH.read_text(encoding="utf-8"))
    workload: list[dict[str, Any]] = []
    for i in range(count):
        template = templates[i % len(templates)]
        workload.append(
            {
                "conversation_id": f"{prefix}-{i:05d}",
                "idempotency_key": f"{prefix}-idem-{i:05d}",
                "transcript": template["transcript"],
            }
        )
    return workload


def summarize_results(
    mode: str,
    total_conversations: int,
    successful: int,
    failed: int,
    latencies_ms: list[float],
    elapsed_sec: float,
) -> dict[str, Any]:
    """Compute latency percentiles and throughput metrics."""
    sorted_lat = sorted(latencies_ms)
    avg_lat = statistics.mean(sorted_lat) if sorted_lat else 0.0
    throughput = successful / elapsed_sec if elapsed_sec > 0 else 0.0
    return {
        "mode": mode,
        "total_conversations_processed": total_conversations,
        "successful_audits": successful,
        "failed_audits": failed,
        "total_elapsed_sec": round(elapsed_sec, 4),
        "avg_latency_ms": round(avg_lat, 3),
        "p50_latency_ms": round(percentile(sorted_lat, 50), 3),
        "p95_latency_ms": round(percentile(sorted_lat, 95), 3),
        "p99_latency_ms": round(percentile(sorted_lat, 99), 3),
        "throughput_conv_per_sec": round(throughput, 2),
        "extrapolated_24h_capacity": int(throughput * 86400),
    }


def run_inprocess_benchmark(count: int, concurrency: int, batch_size: int) -> dict[str, Any]:
    """Benchmark using FastAPI TestClient + isolated temp SQLite database."""
    from fastapi.testclient import TestClient
    from sqlalchemy.orm import sessionmaker

    from app.database import Base, build_engine, get_db
    from app.main import app

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "bench.db"
        bench_engine = build_engine(f"sqlite:///{db_path.as_posix()}")
        Base.metadata.create_all(bind=bench_engine)
        BenchSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=bench_engine)

        def _override_get_db():
            db = BenchSessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = _override_get_db
        try:
            with TestClient(app) as client:
                # Warm up once (model already loaded in lifespan)
                client.get("/api/v1/health")

                # 1. Single-audit concurrent workload
                single_items = build_workload(count, prefix="single-inproc")
                single_latencies: list[float] = []
                single_ok = 0
                single_fail = 0

                def _send_one(item: dict[str, Any]) -> tuple[bool, float]:
                    t0 = time.perf_counter()
                    resp = client.post("/api/v1/audits", json=item)
                    dt = (time.perf_counter() - t0) * 1000.0
                    return resp.status_code == 200, dt

                t_start = time.perf_counter()
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    futures = [pool.submit(_send_one, item) for item in single_items]
                    for fut in as_completed(futures):
                        ok, dt = fut.result()
                        single_latencies.append(dt)
                        if ok:
                            single_ok += 1
                        else:
                            single_fail += 1
                single_elapsed = time.perf_counter() - t_start

                single_summary = summarize_results(
                    mode=f"inprocess_single_concurrent (workers={concurrency})",
                    total_conversations=count,
                    successful=single_ok,
                    failed=single_fail,
                    latencies_ms=single_latencies,
                    elapsed_sec=single_elapsed,
                )

                # 2. Batch-audit workload
                batch_items = build_workload(count, prefix="batch-inproc")
                batches = [
                    batch_items[i : i + batch_size]
                    for i in range(0, len(batch_items), batch_size)
                ]
                batch_latencies: list[float] = []
                batch_ok = 0
                batch_fail = 0

                t_b_start = time.perf_counter()
                for chunk in batches:
                    t0 = time.perf_counter()
                    resp = client.post("/api/v1/audits/batch", json={"conversations": chunk})
                    dt = (time.perf_counter() - t0) * 1000.0
                    batch_latencies.append(dt)
                    if resp.status_code == 200:
                        data = resp.json()
                        batch_ok += int(data["successful_count"])
                        batch_fail += int(data["failed_count"])
                    else:
                        batch_fail += len(chunk)
                batch_elapsed = time.perf_counter() - t_b_start

                batch_summary = summarize_results(
                    mode=f"inprocess_batch (batch_size={batch_size})",
                    total_conversations=count,
                    successful=batch_ok,
                    failed=batch_fail,
                    latencies_ms=batch_latencies,
                    elapsed_sec=batch_elapsed,
                )
        finally:
            app.dependency_overrides.clear()
            bench_engine.dispose()

    return {"single_audit": single_summary, "batch_audit": batch_summary}


def run_http_benchmark(base_url: str, count: int, concurrency: int, batch_size: int) -> dict[str, Any]:
    """Benchmark against a live HTTP FastAPI server."""
    import requests

    url = base_url.rstrip("/")
    single_items = build_workload(count, prefix=f"single-http-{int(time.time())}")
    single_latencies: list[float] = []
    single_ok = 0
    single_fail = 0

    def _post_one(item: dict[str, Any]) -> tuple[bool, float]:
        t0 = time.perf_counter()
        resp = requests.post(f"{url}/api/v1/audits", json=item, timeout=15)
        dt = (time.perf_counter() - t0) * 1000.0
        return resp.status_code == 200, dt

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(_post_one, item) for item in single_items]
        for fut in as_completed(futures):
            ok, dt = fut.result()
            single_latencies.append(dt)
            if ok:
                single_ok += 1
            else:
                single_fail += 1
    single_elapsed = time.perf_counter() - t_start

    single_summary = summarize_results(
        mode=f"http_single_concurrent (workers={concurrency})",
        total_conversations=count,
        successful=single_ok,
        failed=single_fail,
        latencies_ms=single_latencies,
        elapsed_sec=single_elapsed,
    )

    batch_items = build_workload(count, prefix=f"batch-http-{int(time.time())}")
    batches = [batch_items[i : i + batch_size] for i in range(0, len(batch_items), batch_size)]
    batch_latencies: list[float] = []
    batch_ok = 0
    batch_fail = 0

    t_b_start = time.perf_counter()
    for chunk in batches:
        t0 = time.perf_counter()
        resp = requests.post(f"{url}/api/v1/audits/batch", json={"conversations": chunk}, timeout=30)
        dt = (time.perf_counter() - t0) * 1000.0
        batch_latencies.append(dt)
        if resp.status_code == 200:
            data = resp.json()
            batch_ok += int(data["successful_count"])
            batch_fail += int(data["failed_count"])
        else:
            batch_fail += len(chunk)
    batch_elapsed = time.perf_counter() - t_b_start

    batch_summary = summarize_results(
        mode=f"http_batch (batch_size={batch_size})",
        total_conversations=count,
        successful=batch_ok,
        failed=batch_fail,
        latencies_ms=batch_latencies,
        elapsed_sec=batch_elapsed,
    )
    return {"single_audit": single_summary, "batch_audit": batch_summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="VoxShield repeatable performance benchmark")
    parser.add_argument("--count", type=int, default=500, help="Conversations per workload mode")
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent worker threads")
    parser.add_argument("--batch-size", type=int, default=50, help="Conversations per batch request")
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional live server URL (e.g. http://127.0.0.1:8000); omit for in-process TestClient",
    )
    args = parser.parse_args()

    if args.base_url:
        results = run_http_benchmark(args.base_url, args.count, args.concurrency, args.batch_size)
    else:
        results = run_inprocess_benchmark(args.count, args.concurrency, args.batch_size)

    output = {
        "environment": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "benchmark_config": {
            "count_per_mode": args.count,
            "concurrency": args.concurrency,
            "batch_size": args.batch_size,
            "target": args.base_url or "in-process FastAPI TestClient + temp SQLite (WAL)",
        },
        "results": results,
        "note": (
            "Measured on repeatable synthetic sample transcripts locally; extrapolated_24h_capacity "
            "is a linear projection from local throughput and does not claim production 100k traffic."
        ),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

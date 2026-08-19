"""Benchmark the local recommendation API and write measured latency evidence."""

from __future__ import annotations

import argparse
import json
import platform
import time
import tracemalloc
from pathlib import Path
from statistics import mean

import numpy as np
from fastapi.testclient import TestClient

from app.main import create_app
from smartrec_ai.config import load_config
from smartrec_ai.paths import ProjectPaths


def _percentile(values: list[float], percentile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), percentile)) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    paths = ProjectPaths.from_config(config, args.config)
    iterations = args.iterations or config.performance.benchmark_iterations
    warmup = args.warmup if args.warmup is not None else config.performance.benchmark_warmup
    if iterations < 1 or warmup < 0:
        raise ValueError("iterations must be positive and warmup cannot be negative")

    client = TestClient(create_app(args.config))
    for index in range(warmup):
        response = client.get(f"/recommendations/1?k=5&session_id=benchmark-warmup-{index}")
        response.raise_for_status()

    latencies_ms: list[float] = []
    started = time.perf_counter()
    tracemalloc.start()
    successful = 0
    for index in range(iterations):
        request_started = time.perf_counter()
        response = client.get(f"/recommendations/1?k=5&session_id=benchmark-{index}")
        latencies_ms.append((time.perf_counter() - request_started) * 1_000.0)
        if response.status_code == 200 and response.json().get("recommendations"):
            successful += 1
    elapsed_seconds = time.perf_counter() - started
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    output = args.output or paths.reports / "performance" / "api_benchmark.json"
    report = {
        "benchmark": "local_fastapi_recommendations",
        "config": str(args.config.resolve()),
        "model_version": client.get("/ready").json().get("model_version"),
        "warmup_requests": warmup,
        "iterations": iterations,
        "successful_requests": successful,
        "elapsed_seconds": elapsed_seconds,
        "throughput_requests_per_second": iterations / max(elapsed_seconds, 1e-9),
        "latency_ms": {
            "mean": mean(latencies_ms),
            "p50": _percentile(latencies_ms, 50),
            "p95": _percentile(latencies_ms, 95),
            "max": max(latencies_ms),
        },
        "peak_traced_memory_mb": peak_bytes / (1024 * 1024),
        "p95_budget_ms": config.performance.p95_latency_budget_ms,
        "budget_status": (
            "passed"
            if _percentile(latencies_ms, 95) <= config.performance.p95_latency_budget_ms
            else "exceeded"
        ),
        "python": platform.python_version(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"output": str(output), **report["latency_ms"]}, indent=2))
    if successful != iterations:
        raise SystemExit("Benchmark returned an unsuccessful recommendation response")


if __name__ == "__main__":
    main()

"""Audit configuration, evidence artifacts, documentation, and demo provenance."""

from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from smartrec_ai.config import load_config
from smartrec_ai.paths import ProjectPaths
from smartrec_ai.tracking import dataset_fingerprint

REPORTS = (
    "baselines/baseline_comparison.json",
    "content/content_tfidf.json",
    "hybrid/hybrid_weighted.json",
    "retrieval/two_tower.json",
    "ranking/learning_to_rank.json",
    "sequential/session_sequential.json",
    "neural/neural_cf.json",
    "neural/sasrec.json",
    "diversity/diversity_tradeoff.json",
    "multi_seed/multi_seed_study.json",
    "monitoring/drift_report.json",
    "performance/api_benchmark.json",
)


def _check_report(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "status": "missing"}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"path": str(path), "status": "invalid", "error": str(exc)}
    return {
        "path": str(path),
        "status": "valid",
        "top_level_type": type(value).__name__,
        "size_bytes": path.stat().st_size,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    paths = ProjectPaths.from_config(config, args.config)
    sample_path = paths.sample / config.dataset.name / "ratings.csv"
    required_sample_files = [
        paths.sample / config.dataset.name / name
        for name in ("ratings.csv", "movies.csv", "tags.csv")
    ]
    report_checks = [_check_report(paths.reports / report) for report in REPORTS]
    benchmark_path = paths.reports / "performance/api_benchmark.json"
    benchmark_status = "missing"
    if benchmark_path.exists():
        benchmark_status = str(
            json.loads(benchmark_path.read_text(encoding="utf-8")).get("budget_status", "unknown")
        )
    checks = {
        "configuration": "valid",
        "seed": config.project.random_seed,
        "python": platform.python_version(),
        "sample_files": {
            str(path.relative_to(paths.root)): path.exists() for path in required_sample_files
        },
        "dataset_fingerprint": dataset_fingerprint(sample_path),
        "reports": report_checks,
        "benchmark_budget_status": benchmark_status,
        "documentation": "validated by scripts/check_docs.py",
        "pinned_runtime_requirements": {
            "requirements-demo.txt": (paths.root / "requirements-demo.txt").exists(),
            "requirements-dashboard.txt": (paths.root / "requirements-dashboard.txt").exists(),
        },
    }
    report_valid = all(item["status"] == "valid" for item in report_checks)
    sample_valid = all(path.exists() for path in required_sample_files)
    requirements_valid = all(checks["pinned_runtime_requirements"].values())
    status = (
        "passed" if report_valid and sample_valid and requirements_valid else "attention_required"
    )
    result = {
        "status": status,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "config": str(args.config.resolve()),
        "checks": checks,
        "interpretation": (
            "All expected demo evidence and pinned runtime files are present."
            if status == "passed"
            else "One or more evidence inputs are missing or invalid; inspect checks before claiming reproducibility."
        ),
    }
    output = args.output or paths.reports / "reproducibility_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"output": str(output), "status": status}, indent=2))
    if status != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

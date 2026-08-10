"""Track an executed report and optionally register its model artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from smartrec_ai.config import load_config
from smartrec_ai.paths import ProjectPaths
from smartrec_ai.tracking import ModelRegistry, create_tracker, dataset_fingerprint, git_commit


def _flatten_numeric(value: Any, prefix: str = "") -> dict[str, float]:
    """Flatten numeric JSON leaves into MLflow/local-tracker metric names."""

    if isinstance(value, bool):
        return {}
    if isinstance(value, (int, float)):
        return {prefix.rstrip("."): float(value)} if prefix else {}
    if isinstance(value, dict):
        output: dict[str, float] = {}
        for key, child in value.items():
            output.update(_flatten_numeric(child, f"{prefix}{key}."))
        return output
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    paths = ProjectPaths.from_config(config, args.config)
    paths.ensure_directories()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("The experiment report must contain a JSON object")
    dataset_path = paths.sample / config.dataset.name / "ratings.csv"
    metrics = _flatten_numeric(report)
    params = {
        "report_path": str(args.report.resolve()),
        "model_path": str(args.model.resolve()) if args.model else None,
        "dataset": config.dataset.name,
        "evaluation_k": config.evaluation.k,
        "random_seed": config.project.random_seed,
    }
    tags = {
        "source": "scripts/track_experiment.py",
        "git_commit": git_commit(paths.root) or "uncommitted-or-unavailable",
        "dataset_fingerprint": dataset_fingerprint(dataset_path),
    }
    tracker = create_tracker(config.tracking, paths, dataset_path=dataset_path)
    with tracker.start_run(args.run_name or args.report.stem, params=params, tags=tags) as run:
        run.log_metrics(metrics)
        run.log_artifact(args.report)
        if args.model is not None:
            run.log_artifact(args.model)
    registry_entry = None
    if args.model is not None:
        registry_path = paths.root / config.tracking.registry_path
        registry_entry = ModelRegistry(registry_path).register(
            args.model.stem,
            args.model,
            metrics=metrics,
            run_id=run.run_id,
            dataset_fingerprint_value=tags["dataset_fingerprint"],
        )
    print(
        json.dumps(
            {
                "run_id": run.run_id,
                "backend": config.tracking.backend,
                "metrics_logged": len(metrics),
                "registry_entry": registry_entry,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

"""Tests for local experiment lineage and registry promotion semantics."""

from __future__ import annotations

import json
from pathlib import Path

from smartrec_ai.tracking import LocalExperimentTracker, ModelRegistry, dataset_fingerprint


def test_local_tracker_persists_params_metrics_and_artifacts(tmp_path: Path) -> None:
    artifact = tmp_path / "report.json"
    artifact.write_text('{"ndcg": 0.4}', encoding="utf-8")
    tracker = LocalExperimentTracker(tmp_path / "runs", "test-experiment")
    with tracker.start_run("unit", params={"seed": 42}, tags={"stage": "test"}) as run:
        run.log_metric("ndcg", 0.4)
        run.log_artifact(artifact)

    record_path = next((tmp_path / "runs").glob("*.json"))
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["status"] == "FINISHED"
    assert record["params"]["seed"] == 42
    assert record["metrics"]["ndcg"] == 0.4
    assert record["artifacts"][0]["sha256"] == dataset_fingerprint(artifact)


def test_registry_register_promote_and_resolve(tmp_path: Path) -> None:
    artifact = tmp_path / "model.pkl"
    artifact.write_bytes(b"deterministic-model")
    registry = ModelRegistry(tmp_path / "registry.json")
    entry = registry.register("ranker", artifact, metrics={"ndcg": 0.31})
    promoted = registry.promote("ranker", entry["version"])

    assert promoted["stage"] == "production"
    resolved = registry.resolve("ranker")
    assert resolved is not None
    assert resolved["artifact_sha256"] == dataset_fingerprint(artifact)

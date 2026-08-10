"""Small, auditable model registry backed by one atomic JSON document."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from smartrec_ai.tracking.tracker import dataset_fingerprint


class ModelRegistry:
    """Register model artifacts and promote immutable versions by stage/alias."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = RLock()

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"schema_version": 1, "models": {}}
        value = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or not isinstance(value.get("models", {}), dict):
            raise ValueError(f"Invalid model registry document: {self.path}")
        return value

    def _write(self, value: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(self.path)

    def register(
        self,
        name: str,
        artifact: Path | str,
        *,
        metrics: dict[str, float] | None = None,
        run_id: str | None = None,
        dataset_fingerprint_value: str | None = None,
        stage: str = "candidate",
    ) -> dict[str, Any]:
        artifact_path = Path(artifact).expanduser().resolve()
        if not artifact_path.exists() or not artifact_path.is_file():
            raise FileNotFoundError(f"Model artifact does not exist: {artifact_path}")
        version = f"v{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:6]}"
        entry = {
            "name": str(name),
            "version": version,
            "artifact": str(artifact_path),
            "artifact_sha256": dataset_fingerprint(artifact_path),
            "metrics": {key: float(value) for key, value in (metrics or {}).items()},
            "run_id": run_id,
            "dataset_fingerprint": dataset_fingerprint_value,
            "stage": stage,
            "registered_at_utc": datetime.now(UTC).isoformat(),
        }
        with self._lock:
            document = self._read()
            document["models"].setdefault(str(name), []).append(entry)
            self._write(document)
        return entry

    def promote(self, name: str, version: str, stage: str = "production") -> dict[str, Any]:
        with self._lock:
            document = self._read()
            entries = document["models"].get(str(name), [])
            selected = next((entry for entry in entries if entry["version"] == version), None)
            if selected is None:
                raise KeyError(f"Unknown model version: {name}/{version}")
            for entry in entries:
                if entry.get("stage") == stage:
                    entry["stage"] = "archived"
            selected["stage"] = stage
            self._write(document)
            return dict(selected)

    def list(self, name: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            document = self._read()
            names = [str(name)] if name is not None else sorted(document["models"])
            return [dict(entry) for key in names for entry in document["models"].get(key, [])]

    def resolve(self, name: str, stage: str = "production") -> dict[str, Any] | None:
        entries = self.list(name)
        candidates = [entry for entry in entries if entry.get("stage") == stage]
        return dict(candidates[-1]) if candidates else None

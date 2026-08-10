"""Backend-agnostic experiment lineage with a dependency-free local backend."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess  # nosec B404
import time
from collections.abc import Mapping
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from smartrec_ai.config import TrackingSettings
from smartrec_ai.paths import ProjectPaths


def _json_safe(value: Any) -> Any:
    """Convert common scientific Python values into stable JSON primitives."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


def dataset_fingerprint(path: Path) -> str:
    """Hash a dataset file or deterministic directory manifest without loading it."""

    digest = hashlib.sha256()
    if path.is_file():
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    if not path.exists():
        return "missing"
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        digest.update(str(child.relative_to(path)).encode("utf-8"))
        digest.update(str(child.stat().st_size).encode("ascii"))
        with child.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def git_commit(root: Path) -> str | None:
    """Return the current commit when the project is inside a Git worktree."""

    try:
        git_executable = shutil.which("git")
        if git_executable is None:
            return None
        result = subprocess.run(  # nosec B603
            [git_executable, "-C", str(root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = result.stdout.strip()
    return value if result.returncode == 0 and value else None


class RunHandle(Protocol):
    """Common run operations used by scripts and notebooks."""

    run_id: str

    def log_param(self, name: str, value: Any) -> None: ...

    def log_params(self, values: Mapping[str, Any]) -> None: ...

    def log_metric(self, name: str, value: float, step: int | None = None) -> None: ...

    def log_metrics(self, values: Mapping[str, float]) -> None: ...

    def log_artifact(self, path: Path | str) -> None: ...

    def set_tag(self, name: str, value: Any) -> None: ...

    def end(self, status: str = "FINISHED") -> None: ...


class ExperimentTracker(Protocol):
    """Protocol implemented by the local and optional MLflow backends."""

    def start_run(
        self,
        run_name: str,
        *,
        params: Mapping[str, Any] | None = None,
        tags: Mapping[str, Any] | None = None,
    ) -> RunHandle: ...


class LocalRun(AbstractContextManager["LocalRun"]):
    """Durable JSON run handle; every mutation is flushed for crash visibility."""

    def __init__(
        self,
        output_path: Path,
        run_id: str,
        experiment_name: str,
        run_name: str,
        params: Mapping[str, Any] | None,
        tags: Mapping[str, Any] | None,
        metadata: Mapping[str, Any] | None,
    ) -> None:
        self.output_path = output_path
        self.run_id = run_id
        self._started = time.perf_counter()
        self._record: dict[str, Any] = {
            "run_id": run_id,
            "experiment_name": experiment_name,
            "run_name": run_name,
            "status": "RUNNING",
            "started_at_utc": datetime.now(UTC).isoformat(),
            "ended_at_utc": None,
            "duration_seconds": None,
            "params": _json_safe(dict(params or {})),
            "metrics": {},
            "metric_history": [],
            "tags": _json_safe(dict(tags or {})),
            "artifacts": [],
            "metadata": _json_safe(dict(metadata or {})),
        }
        self._flush()

    def _flush(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.output_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._record, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(self.output_path)

    def log_param(self, name: str, value: Any) -> None:
        self._record["params"][str(name)] = _json_safe(value)
        self._flush()

    def log_params(self, values: Mapping[str, Any]) -> None:
        for name, value in values.items():
            self._record["params"][str(name)] = _json_safe(value)
        self._flush()

    def log_metric(self, name: str, value: float, step: int | None = None) -> None:
        numeric = float(value)
        self._record["metrics"][str(name)] = numeric
        if step is not None:
            self._record["metric_history"].append(
                {"name": str(name), "value": numeric, "step": int(step)}
            )
        self._flush()

    def log_metrics(self, values: Mapping[str, float]) -> None:
        for name, value in values.items():
            self._record["metrics"][str(name)] = float(value)
        self._flush()

    def log_artifact(self, path: Path | str) -> None:
        artifact = Path(path).expanduser().resolve()
        if not artifact.exists() or not artifact.is_file():
            raise FileNotFoundError(f"Artifact does not exist or is not a file: {artifact}")
        self._record["artifacts"].append(
            {
                "path": str(artifact),
                "size_bytes": artifact.stat().st_size,
                "sha256": dataset_fingerprint(artifact),
            }
        )
        self._flush()

    def set_tag(self, name: str, value: Any) -> None:
        self._record["tags"][str(name)] = _json_safe(value)
        self._flush()

    def end(self, status: str = "FINISHED") -> None:
        if self._record["status"] != "RUNNING":
            return
        self._record["status"] = str(status)
        self._record["ended_at_utc"] = datetime.now(UTC).isoformat()
        self._record["duration_seconds"] = round(time.perf_counter() - self._started, 6)
        self._flush()

    def __enter__(self) -> LocalRun:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.end("FAILED" if exc_type is not None else "FINISHED")


class LocalExperimentTracker:
    """Filesystem tracker suitable for demos, CI, and reproducible offline runs."""

    def __init__(
        self,
        root: Path,
        experiment_name: str = "smartrec-ai",
        default_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.root = root
        self.experiment_name = experiment_name
        self.default_metadata = dict(default_metadata or {})

    def start_run(
        self,
        run_name: str,
        *,
        params: Mapping[str, Any] | None = None,
        tags: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> LocalRun:
        run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
        merged_metadata = {**self.default_metadata, **dict(metadata or {})}
        return LocalRun(
            self.root / f"{run_id}.json",
            run_id,
            self.experiment_name,
            run_name,
            params,
            tags,
            merged_metadata,
        )


class MlflowRun(AbstractContextManager["MlflowRun"]):
    """Small optional MLflow adapter, imported only when explicitly configured."""

    def __init__(self, active_run: Any) -> None:
        self._active_run = active_run
        self.run_id = str(active_run.info.run_id)

    def log_param(self, name: str, value: Any) -> None:
        import mlflow  # type: ignore[import-not-found]

        mlflow.log_param(name, _json_safe(value))

    def log_params(self, values: Mapping[str, Any]) -> None:
        import mlflow  # type: ignore[import-not-found]

        mlflow.log_params({str(key): _json_safe(value) for key, value in values.items()})

    def log_metric(self, name: str, value: float, step: int | None = None) -> None:
        import mlflow  # type: ignore[import-not-found]

        mlflow.log_metric(name, float(value), step=step)

    def log_metrics(self, values: Mapping[str, float]) -> None:
        import mlflow  # type: ignore[import-not-found]

        mlflow.log_metrics({str(key): float(value) for key, value in values.items()})

    def log_artifact(self, path: Path | str) -> None:
        import mlflow  # type: ignore[import-not-found]

        mlflow.log_artifact(str(Path(path).expanduser().resolve()))

    def set_tag(self, name: str, value: Any) -> None:
        import mlflow  # type: ignore[import-not-found]

        mlflow.set_tag(name, _json_safe(value))

    def end(self, status: str = "FINISHED") -> None:
        import mlflow  # type: ignore[import-not-found]

        mlflow.end_run(status=status)

    def __enter__(self) -> MlflowRun:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.end("FAILED" if exc_type is not None else "FINISHED")


class MlflowExperimentTracker:
    """MLflow adapter retained as an opt-in production backend."""

    def __init__(self, tracking_uri: str, experiment_name: str) -> None:
        import mlflow  # type: ignore[import-not-found]

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        self.experiment_name = experiment_name

    def start_run(
        self,
        run_name: str,
        *,
        params: Mapping[str, Any] | None = None,
        tags: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> MlflowRun:
        import mlflow  # type: ignore[import-not-found]

        active = mlflow.start_run(run_name=run_name, tags=dict(tags or {}))
        handle = MlflowRun(active)
        if params:
            handle.log_params(params)
        if metadata:
            handle.set_tag("metadata", json.dumps(_json_safe(metadata), sort_keys=True))
        return handle


def create_tracker(
    settings: TrackingSettings,
    paths: ProjectPaths,
    *,
    dataset_path: Path | None = None,
) -> ExperimentTracker:
    """Construct the configured tracker and attach common reproducibility metadata."""

    if settings.backend == "mlflow":
        return MlflowExperimentTracker(settings.tracking_uri, settings.experiment_name)
    return LocalExperimentTracker(
        paths.experiments,
        settings.experiment_name,
        default_metadata={
            "git_commit": git_commit(paths.root),
            "dataset_fingerprint": dataset_fingerprint(dataset_path) if dataset_path else None,
        },
    )

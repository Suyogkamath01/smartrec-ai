"""Filesystem conventions shared by offline jobs and online services."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from smartrec_ai.config import AppConfig


@dataclass(frozen=True, slots=True)
class ProjectPaths:
    """Resolved, repository-relative paths for a configuration."""

    root: Path
    raw: Path
    interim: Path
    processed: Path
    sample: Path
    models: Path
    reports: Path
    experiments: Path
    manifests: Path

    @classmethod
    def from_config(cls, config: AppConfig, config_path: Path | None = None) -> ProjectPaths:
        configured_root = os.getenv("SMARTREC_PROJECT_ROOT")
        if configured_root:
            root = Path(configured_root).expanduser().resolve()
        elif config_path is not None:
            root = config_path.resolve().parent.parent
        else:
            root = Path.cwd().resolve()

        def resolve(relative_path: str) -> Path:
            return (root / relative_path).resolve()

        return cls(
            root=root,
            raw=resolve(config.storage.raw_dir),
            interim=resolve(config.storage.interim_dir),
            processed=resolve(config.storage.processed_dir),
            sample=resolve(config.storage.sample_dir),
            models=resolve(config.storage.model_dir),
            reports=resolve(config.storage.report_dir),
            experiments=resolve(config.storage.experiment_dir),
            manifests=resolve(config.storage.manifest_dir),
        )

    @property
    def required_directories(self) -> tuple[Path, ...]:
        return (
            self.raw,
            self.interim,
            self.processed,
            self.sample,
            self.models,
            self.reports,
            self.experiments,
            self.manifests,
        )

    def ensure_directories(self) -> None:
        """Create configured artifact directories if they are absent."""

        for directory in self.required_directories:
            directory.mkdir(parents=True, exist_ok=True)

    def is_ready(self) -> bool:
        """Return whether all configured artifact directories exist."""

        return all(directory.is_dir() for directory in self.required_directories)

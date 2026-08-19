"""MovieLens download, extraction, table loading, and manifest utilities."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import pandas as pd
from pydantic import BaseModel, Field

from smartrec_ai.config import AppConfig
from smartrec_ai.logging import get_logger
from smartrec_ai.paths import ProjectPaths

LOGGER = get_logger(__name__)


class FileManifest(BaseModel):
    """Immutable facts recorded for one downloaded or extracted file."""

    relative_path: str
    size_bytes: int = Field(ge=0)
    sha256: str


class DatasetManifest(BaseModel):
    """Reproducibility metadata for a dataset acquisition."""

    dataset: str
    source_url: str
    archive_path: str
    archive_sha256: str
    archive_size_bytes: int = Field(ge=0)
    downloaded_at_utc: str
    extracted_root: str
    files: dict[str, FileManifest]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate a file checksum without loading the file into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_extract(archive_path: Path, destination: Path) -> None:
    """Extract a ZIP while rejecting path traversal entries."""

    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            try:
                target.relative_to(root)
            except ValueError as exc:
                raise ValueError(
                    f"Unsafe archive member outside extraction root: {member.filename}"
                ) from exc
        archive.extractall(destination)


def _download(url: str, destination: Path, timeout_seconds: int) -> None:
    """Download to a temporary file and atomically move it into place."""

    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("Dataset downloads require a valid HTTPS URL")
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = Request(url, headers={"User-Agent": "SmartRec-AI/0.1"})
    try:
        with (
            urlopen(request, timeout=timeout_seconds) as response,  # nosec B310
            temporary.open("wb") as handle,
        ):
            shutil.copyfileobj(response, handle, length=1024 * 1024)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _find_unique_file(root: Path, file_name: str) -> Path:
    matches = list(root.rglob(file_name))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {file_name} below {root}; found {len(matches)}"
        )
    return matches[0]


def load_movielens_tables(data_root: Path) -> dict[str, pd.DataFrame]:
    """Load native MovieLens CSV tables using explicit dtypes where practical."""

    ratings_path = _find_unique_file(data_root, "ratings.csv")
    movies_path = _find_unique_file(data_root, "movies.csv")
    tags_path = _find_unique_file(data_root, "tags.csv")
    return {
        "ratings": pd.read_csv(
            ratings_path,
            usecols=["userId", "movieId", "rating", "timestamp"],
            dtype={
                "userId": "int64",
                "movieId": "int64",
                "rating": "float32",
                "timestamp": "int64",
            },
        ),
        "movies": pd.read_csv(
            movies_path,
            usecols=["movieId", "title", "genres"],
            dtype={"movieId": "int64", "title": "string", "genres": "string"},
        ),
        "tags": pd.read_csv(
            tags_path,
            usecols=["userId", "movieId", "tag", "timestamp"],
            dtype={"userId": "int64", "movieId": "int64", "tag": "string", "timestamp": "int64"},
        ),
    }


def download_movielens(
    config: AppConfig,
    paths: ProjectPaths,
    force: bool = False,
) -> tuple[Path, DatasetManifest]:
    """Download, checksum, safely extract, and manifest MovieLens 25M."""

    dataset_root = paths.raw / config.dataset.name
    dataset_root.mkdir(parents=True, exist_ok=True)
    archive_path = dataset_root / config.dataset.archive_name
    extraction_root = dataset_root / "extracted"

    if force or not archive_path.exists():
        LOGGER.info("dataset_download_started", url=config.dataset.source_url)
        started = time.perf_counter()
        _download(config.dataset.source_url, archive_path, config.dataset.download_timeout_seconds)
        LOGGER.info(
            "dataset_download_finished",
            size_bytes=archive_path.stat().st_size,
            duration_seconds=round(time.perf_counter() - started, 3),
        )
    else:
        LOGGER.info("dataset_archive_reused", path=str(archive_path))

    archive_sha256 = sha256_file(archive_path)
    if config.dataset.checksum_sha256 and archive_sha256 != config.dataset.checksum_sha256:
        raise ValueError(
            f"Checksum mismatch for {archive_path}: expected {config.dataset.checksum_sha256}, "
            f"received {archive_sha256}"
        )

    if force or not extraction_root.exists():
        if extraction_root.exists():
            shutil.rmtree(extraction_root)
        _safe_extract(archive_path, extraction_root)

    files: dict[str, FileManifest] = {}
    for expected_file in config.dataset.expected_files:
        file_path = _find_unique_file(extraction_root, expected_file)
        files[expected_file] = FileManifest(
            relative_path=str(file_path.relative_to(paths.root)),
            size_bytes=file_path.stat().st_size,
            sha256=sha256_file(file_path),
        )

    manifest = DatasetManifest(
        dataset=config.dataset.name,
        source_url=config.dataset.source_url,
        archive_path=str(archive_path.relative_to(paths.root)),
        archive_sha256=archive_sha256,
        archive_size_bytes=archive_path.stat().st_size,
        downloaded_at_utc=datetime.now(UTC).isoformat(),
        extracted_root=str(extraction_root.relative_to(paths.root)),
        files=files,
    )
    manifest_path = paths.manifests / f"{config.dataset.name}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    LOGGER.info("dataset_manifest_written", path=str(manifest_path))
    return extraction_root, manifest


def manifest_as_dict(manifest: DatasetManifest) -> dict[str, Any]:
    """Return a JSON-compatible manifest mapping for pipeline metadata."""

    return json.loads(manifest.model_dump_json())

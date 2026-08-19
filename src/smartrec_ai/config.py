"""Typed, configuration-driven settings for SmartRec AI."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    """Base model that rejects misspelled configuration keys."""

    model_config = ConfigDict(extra="forbid")


class ProjectSettings(StrictModel):
    name: str = "smartrec-ai"
    environment: str = "development"
    random_seed: int = Field(default=42, ge=0)
    log_level: str = "INFO"


class DatasetSettings(StrictModel):
    name: str = "movielens-25m"
    source_url: str
    archive_name: str
    expected_files: list[str] = Field(min_length=1)
    checksum_sha256: str | None = None
    download_timeout_seconds: int = Field(default=120, ge=1)
    minimum_interactions_per_user: int = Field(default=1, ge=1)
    minimum_interactions_per_item: int = Field(default=1, ge=1)
    demo_users: int | None = Field(default=None, ge=1)
    demo_max_interactions: int | None = Field(default=None, ge=1)


class SplitSettings(StrictModel):
    strategy: Literal["temporal_user_last"] = "temporal_user_last"
    validation_fraction: float = Field(default=0.1, gt=0, lt=1)
    test_fraction: float = Field(default=0.2, gt=0, lt=1)
    min_train_interactions: int = Field(default=1, ge=1)


class FeatureSettings(StrictModel):
    text_representation: Literal["tfidf", "sentence_transformer"] = "tfidf"
    max_text_features: int = Field(default=20_000, ge=100)
    text_min_df: int = Field(default=2, ge=1)
    text_ngram_max: int = Field(default=2, ge=1, le=3)
    include_tags: bool = True
    sentence_transformer_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    user_history_length: int = Field(default=50, ge=1)
    enable_context: bool = True


class RetrievalSettings(StrictModel):
    candidate_k: int = Field(default=200, ge=1)
    embedding_dimension: int = Field(default=64, ge=8)
    ann_index: Literal["faiss", "exact"] = "faiss"
    epochs: int = Field(default=3, ge=1)
    negative_samples: int = Field(default=2, ge=1)
    learning_rate: float = Field(default=0.03, gt=0, le=1)
    regularization: float = Field(default=1e-4, ge=0, le=1)
    history_weight: float = Field(default=0.35, ge=0, le=2)
    content_weight: float = Field(default=0.25, ge=0, le=2)
    positive_rating_threshold: float = Field(default=4.0, ge=0.5, le=5.0)


class RankingSettings(StrictModel):
    model: Literal["lightgbm", "pairwise_linear", "logistic_regression", "none"] = "lightgbm"
    top_k: int = Field(default=10, ge=1)
    feature_version: str = "v1"
    epochs: int = Field(default=15, ge=1)
    pairs_per_group: int = Field(default=50, ge=1)
    learning_rate: float = Field(default=0.03, gt=0, le=1)
    regularization: float = Field(default=0.001, ge=0, le=1)
    retrieval_prior_weight: float = Field(default=0.35, ge=0, le=1)


class DiversitySettings(StrictModel):
    enabled: bool = True
    mmr_lambda: float = Field(default=0.75, ge=0, le=1)
    max_items_per_category: int = Field(default=3, ge=1)
    candidate_pool: int = Field(default=50, ge=1)
    novelty_weight: float = Field(default=0.05, ge=0, le=2)
    long_tail_weight: float = Field(default=0.05, ge=0, le=2)
    serendipity_weight: float = Field(default=0.05, ge=0, le=2)
    max_text_features: int = Field(default=20_000, ge=100)


class AdaptiveRerankingSettings(StrictModel):
    """Research controls for adaptive context/exposure-aware reranking."""

    enabled: bool = False
    activity_reference: int = Field(default=10, ge=1)
    session_reference: int = Field(default=5, ge=1)
    sparse_user_lambda_delta: float = Field(default=0.15, ge=0, le=1)
    short_session_lambda_delta: float = Field(default=0.10, ge=0, le=1)
    base_long_tail_target: float = Field(default=0.25, ge=0, le=1)
    long_tail_target_boost: float = Field(default=0.15, ge=0, le=1)
    exposure_balance_weight: float = Field(default=0.20, ge=0, le=2)


class StorageSettings(StrictModel):
    shared_state_backend: Literal["local", "redis"] = "local"
    redis_url: str = "redis://localhost:6379/0"
    redis_key_prefix: str = "smartrec"
    raw_dir: str = "data/raw"
    interim_dir: str = "data/interim"
    processed_dir: str = "data/processed"
    sample_dir: str = "data/sample"
    model_dir: str = "models"
    report_dir: str = "reports"
    experiment_dir: str = "experiments/runs"
    manifest_dir: str = "data/manifests"


class APISettings(StrictModel):
    host: str = "0.0.0.0"  # nosec B104
    port: int = Field(default=8000, ge=1, le=65_535)
    default_k: int = Field(default=10, ge=1)
    max_k: int = Field(default=100, ge=1)
    request_timeout_ms: int = Field(default=500, ge=1)
    max_request_bytes: int = Field(default=1_048_576, ge=1)
    cors_origins: list[str] = Field(default_factory=list)
    rate_limit_per_minute: int = Field(default=120, ge=1)
    cache_ttl_seconds: int = Field(default=30, ge=0, le=86_400)
    cache_max_entries: int = Field(default=10_000, ge=100)
    model_version: str = "demo-mmr-exposure-v1"
    model_artifact: str = "models/diversity/mmr_exposure_reranker.pkl"
    persist_events: bool = True


class MonitoringSettings(StrictModel):
    enabled: bool = True
    drift_window_days: int = Field(default=7, ge=1)
    low_coverage_threshold: float = Field(default=0.05, ge=0, le=1)
    high_popularity_concentration_threshold: float = Field(default=0.5, ge=0, le=1)
    drift_psi_threshold: float = Field(default=0.2, ge=0)
    drift_ks_pvalue_threshold: float = Field(default=0.05, gt=0, le=1)
    minimum_window_events: int = Field(default=30, ge=2)
    monitor_window_size: int = Field(default=2_000, ge=10)
    high_latency_p95_ms: float = Field(default=500.0, gt=0)
    error_rate_threshold: float = Field(default=0.05, ge=0, le=1)
    reference_sample_rows: int = Field(default=10_000, ge=100)


class SecuritySettings(StrictModel):
    """Secure-by-default HTTP boundary settings."""

    trusted_hosts: list[str] = Field(
        default_factory=lambda: ["localhost", "127.0.0.1", "testserver", "api"]
    )
    security_headers_enabled: bool = True
    hsts_enabled: bool = False
    api_key_env_var: str = "SMARTREC_API_KEY"
    require_api_key: bool = False
    verify_model_checksum: bool = False


class PerformanceSettings(StrictModel):
    """Repeatable CPU benchmark controls and service-level objectives."""

    benchmark_warmup: int = Field(default=5, ge=0)
    benchmark_iterations: int = Field(default=50, ge=1)
    p95_latency_budget_ms: float = Field(default=500.0, gt=0)


class TrackingSettings(StrictModel):
    """Experiment lineage and lightweight model-registry settings."""

    backend: Literal["local", "mlflow"] = "local"
    tracking_uri: str = "mlruns"
    experiment_name: str = "smartrec-ai"
    registry_path: str = "models/registry.json"


class QualitySettings(StrictModel):
    """Data-quality thresholds used to fail fast on unsafe inputs."""

    max_missing_fraction: float = Field(default=0.01, ge=0, le=1)
    fail_on_duplicate_interactions: bool = True
    fail_on_invalid_timestamps: bool = True
    fail_on_orphan_interactions: bool = True


class EDASettings(StrictModel):
    """Resource limits and output settings for reproducible EDA."""

    enabled: bool = True
    max_points_per_plot: int = Field(default=100_000, ge=1_000)
    figure_dpi: int = Field(default=140, ge=72, le=300)
    output_subdir: str = "eda"


class EvaluationSettings(StrictModel):
    """Controls for deterministic offline recommendation evaluation."""

    k: int = Field(default=10, ge=1)
    minimum_relevance_rating: float = Field(default=4.0, ge=0.5, le=5.0)
    max_users: int = Field(default=1_000, ge=1)
    bootstrap_samples: int = Field(default=200, ge=0)


class MultiSeedSettings(StrictModel):
    """Repeated-seed stability study controls for research reporting."""

    enabled: bool = True
    seeds: list[int] = Field(default_factory=lambda: [42, 43, 44], min_length=2)
    models: list[Literal["popularity", "matrix_factorization", "bpr", "als"]] = Field(
        default_factory=lambda: cast(
            list[Literal["popularity", "matrix_factorization", "bpr", "als"]],
            ["popularity", "matrix_factorization", "bpr", "als"],
        ),
        min_length=1,
    )
    max_users: int = Field(default=300, ge=1)
    bootstrap_samples: int = Field(default=200, ge=0)
    output_subdir: str = "multi_seed"


class BaselineSettings(StrictModel):
    """Resource limits for CPU-compatible baseline training."""

    factors: int = Field(default=32, ge=2)
    iterations: int = Field(default=5, ge=1)
    bpr_epochs: int = Field(default=5, ge=1)
    neighbors: int = Field(default=20, ge=1)


class HybridSettings(StrictModel):
    """Weighted candidate-source blending controls."""

    collaborative_weight: float = Field(default=0.50, ge=0, le=1)
    content_weight: float = Field(default=0.25, ge=0, le=1)
    popularity_weight: float = Field(default=0.15, ge=0, le=1)
    trending_weight: float = Field(default=0.10, ge=0, le=1)
    candidate_pool: int = Field(default=50, ge=1)
    score_normalization: Literal["minmax", "rank"] = "minmax"
    cold_start_exploration_weight: float = Field(default=0.20, ge=0, le=1)


class SequentialSettings(StrictModel):
    """Controls for session and next-item sequence modelling."""

    max_history: int = Field(default=20, ge=1)
    first_order_weight: float = Field(default=0.30, ge=0, le=2)
    second_order_weight: float = Field(default=0.50, ge=0, le=2)
    recency_weight: float = Field(default=0.10, ge=0, le=2)
    popularity_weight: float = Field(default=0.10, ge=0, le=2)
    transition_horizon: int = Field(default=3, ge=1, le=10)
    recency_half_life_days: float = Field(default=30.0, gt=0, le=3650)


class NeuralCFSettings(StrictModel):
    """CPU-safe MLP neural collaborative-filtering controls."""

    embedding_dimension: int = Field(default=16, ge=4)
    hidden_dimension: int = Field(default=32, ge=4)
    epochs: int = Field(default=2, ge=1)
    negative_samples: int = Field(default=1, ge=1)
    learning_rate: float = Field(default=0.02, gt=0, le=1)
    regularization: float = Field(default=1e-4, ge=0, le=1)
    positive_rating_threshold: float = Field(default=4.0, ge=0.5, le=5.0)
    max_training_examples: int = Field(default=5_000, ge=100)


class NeuralSequentialSettings(StrictModel):
    """Lightweight SASRec-style attention controls for CPU experiments."""

    embedding_dimension: int = Field(default=16, ge=4)
    max_history: int = Field(default=20, ge=1)
    epochs: int = Field(default=2, ge=1)
    negative_samples: int = Field(default=1, ge=1)
    learning_rate: float = Field(default=0.02, gt=0, le=1)
    regularization: float = Field(default=1e-4, ge=0, le=1)
    max_training_examples: int = Field(default=20_000, ge=100)


class StreamingSettings(StrictModel):
    """Online event transport and consumer controls."""

    backend: Literal["local", "redis"] = "local"
    redis_url: str = "redis://localhost:6379/0"
    stream_name: str = "smartrec:interaction-events"
    max_events: int = Field(default=100_000, ge=1)
    consumer_batch_size: int = Field(default=100, ge=1, le=10_000)
    max_retries: int = Field(default=3, ge=1, le=20)
    generator_session_length: int = Field(default=5, ge=1, le=100)


class AppConfig(StrictModel):
    """Complete validated configuration for one reproducible run."""

    project: ProjectSettings = Field(default_factory=ProjectSettings)
    dataset: DatasetSettings
    split: SplitSettings = Field(default_factory=SplitSettings)
    features: FeatureSettings = Field(default_factory=FeatureSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    ranking: RankingSettings = Field(default_factory=RankingSettings)
    diversity: DiversitySettings = Field(default_factory=DiversitySettings)
    adaptive_reranking: AdaptiveRerankingSettings = Field(default_factory=AdaptiveRerankingSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    api: APISettings = Field(default_factory=APISettings)
    monitoring: MonitoringSettings = Field(default_factory=MonitoringSettings)
    quality: QualitySettings = Field(default_factory=QualitySettings)
    eda: EDASettings = Field(default_factory=EDASettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    multi_seed: MultiSeedSettings = Field(default_factory=MultiSeedSettings)
    baselines: BaselineSettings = Field(default_factory=BaselineSettings)
    hybrid: HybridSettings = Field(default_factory=HybridSettings)
    sequential: SequentialSettings = Field(default_factory=SequentialSettings)
    neural_cf: NeuralCFSettings = Field(default_factory=NeuralCFSettings)
    neural_sequential: NeuralSequentialSettings = Field(default_factory=NeuralSequentialSettings)
    streaming: StreamingSettings = Field(default_factory=StreamingSettings)
    tracking: TrackingSettings = Field(default_factory=TrackingSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    performance: PerformanceSettings = Field(default_factory=PerformanceSettings)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge nested YAML mappings while replacing scalar and list values."""

    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    return raw


def _load_with_inheritance(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    resolved = path.resolve()
    active = set() if seen is None else seen
    if resolved in active:
        chain = " -> ".join(str(item) for item in [*active, resolved])
        raise ValueError(f"Configuration inheritance cycle detected: {chain}")
    active.add(resolved)
    raw = _read_yaml(resolved)
    parent_name = raw.pop("extends", None)
    if parent_name is None:
        active.remove(resolved)
        return raw
    parent = _load_with_inheritance(resolved.parent / str(parent_name), active)
    active.remove(resolved)
    return _deep_merge(parent, raw)


def default_config_path() -> Path:
    """Return the configured file, defaulting to the repository demo config."""

    configured = os.getenv("SMARTREC_CONFIG")
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[2] / "configs" / "demo.yaml"


def load_config(path: Path | str | None = None) -> AppConfig:
    """Load and validate a YAML configuration, including its optional parent."""

    config_path = Path(path) if path is not None else default_config_path()
    return AppConfig.model_validate(_load_with_inheritance(config_path))

# SmartRec AI repository guide

This is the file-by-file map for SmartRec AI. Captions are written for this
repository specifically: they describe why each tracked file exists and where
it fits in the recommendation platform.

## Project controls and runtime entry points

| File | Personalised caption |
|---|---|
| `.dockerignore` | Keeps build contexts small while explicitly retaining the production reranker and registry metadata needed by the API image. |
| `.env.example` | Safe starting point for local configuration without publishing API keys or hosted secrets. |
| `.github/workflows/ci.yml` | The repository’s quality gate: tests, coverage, formatting, typing, security scans, docs validation, Compose checks, and container builds. |
| `.gitignore` | Prevents local environments, caches, credentials, and generated heavyweight outputs from entering the research history. |
| `.mailmap` | Normalises the sole author identity in Git history. |
| `.pre-commit-config.yaml` | Runs the same formatting and linting discipline before a commit leaves the local checkout. |
| `.streamlit/config.toml` | Root Streamlit presentation defaults for local dashboard runs. |
| `LICENSE` | Defines the MIT terms under which the SmartRec code is shared. |
| `Makefile` | The project’s reproducible command surface, from sample creation and training to audits and deployment checks. |
| `pyproject.toml` | Declares the package, supported Python versions, optional research/service extras, and quality-tool configuration. |
| `requirements.txt` | Lean runtime dependencies for the API-oriented environment. |
| `requirements-demo.txt` | Pinned CPU-serving dependencies used by the reproducible API/demo container. |
| `requirements-dashboard.txt` | Dashboard-only dependency set that keeps Streamlit packages separate from FastAPI pins. |
| `docker-compose.yml` | Local two-service composition for the API and dashboard, with optional Redis-backed profiles. |
| `render.yaml` | Render’s reproducible service definition for the hosted API branch. |

## API and service layer

| File | Personalised caption |
|---|---|
| `app/main.py` | FastAPI composition root with authentication, request limits, trusted hosts, security headers, metrics, readiness, and error handling. |
| `app/api/routes.py` | Public recommendation, feedback, session, catalogue, model, monitoring, and event endpoints. |
| `app/api/__init__.py` | Keeps the API package importable as a clean application boundary. |
| `app/dependencies/providers.py` | Small dependency providers that keep route construction testable. |
| `app/dependencies/__init__.py` | Marks the dependency layer as a package. |
| `app/schemas/api.py` | Typed request and response contracts that prevent the dashboard and API from silently drifting apart. |
| `app/schemas/__init__.py` | Package marker for the API schema namespace. |
| `app/services/container.py` | Builds the configured recommender, storage, streaming, monitoring, and registry services together. |
| `app/services/recommendation.py` | Serving orchestration: model loading, recommendation shaping, explanations, feedback, similar items, and cold-start paths. |
| `app/services/storage.py` | Crash-tolerant local profiles, events, cache, and feedback state with external-store replacement boundaries. |
| `app/services/streaming.py` | Event publication and consumption state for local replay or optional Redis streaming. |
| `app/services/metrics.py` | Low-cardinality Prometheus counters, histograms, and gauges used by the API and dashboard. |
| `app/services/__init__.py` | Package marker for the application service layer. |
| `app/__init__.py` | Package marker for the FastAPI application. |

## Dashboard files

| File | Personalised caption |
|---|---|
| `dashboards/streamlit_app.py` | The user-facing SmartRec experience: recommendation controls, explanations, feedback, research analytics, scorecard, and system health. |
| `dashboards/client.py` | Authenticated HTTP client that translates dashboard actions into API requests and user-friendly failures. |
| `dashboards/data.py` | Audit-friendly loader for executed reports, cohort tables, data-quality facts, and research scorecard evidence. |
| `dashboards/__init__.py` | Package marker for the hosted dashboard module. |
| `dashboards/.streamlit/config.toml` | Dashboard-specific Streamlit theme and runtime presentation settings. |
| `dashboards/.gitkeep` | Retains the dashboard directory in minimal checkouts before source files are present. |

## Configuration, containers, and deployment

| File | Personalised caption |
|---|---|
| `configs/base.yaml` | Shared defaults for paths, seeds, evaluation, storage, streaming, API limits, and security. |
| `configs/demo.yaml` | CPU-compatible local research configuration with deterministic sample boundaries. |
| `configs/production.example.yaml` | Production hand-off template showing the managed Redis/PostgreSQL boundary before scaling. |
| `configs/render.yaml` | The live single-instance Render configuration, including the pinned MMR artifact and Streamlit CORS origin. |
| `docker/api.Dockerfile` | Builds the non-root FastAPI image with source code, sample data, and the production model artifact. |
| `docker/dashboard.Dockerfile` | Builds the separate Streamlit image so dashboard dependencies cannot override API dependencies. |
| `infrastructure/README.md` | Explains where managed infrastructure should replace local state for a larger deployment. |
| `infrastructure/.gitkeep` | Keeps the future infrastructure-as-code boundary visible. |

## Core SmartRec library

| File | Personalised caption |
|---|---|
| `src/smartrec_ai/config.py` | Validates inherited YAML settings and resolves environment-specific project paths. |
| `src/smartrec_ai/paths.py` | Gives every pipeline stage one explicit, testable location for data, models, reports, and experiments. |
| `src/smartrec_ai/cli.py` | Provides the lightweight `smartrec` command for configuration checks and local operations. |
| `src/smartrec_ai/logging.py` | Keeps experiment and service logs structured enough to inspect without exposing sensitive request data. |
| `src/smartrec_ai/reproducibility.py` | Seeds Python, NumPy, and optional PyTorch paths for repeatable experiments. |
| `src/smartrec_ai/__init__.py` | Stores the package identity and service version used in health responses. |
| `src/smartrec_ai/utils/__init__.py` | Package boundary for small shared utilities. |
| `src/smartrec_ai/data/movielens.py` | Loads and normalises MovieLens ratings, movies, and tags while preserving dataset provenance. |
| `src/smartrec_ai/data/splitting.py` | Implements the chronological user-last split that protects future interactions from training leakage. |
| `src/smartrec_ai/data/validation.py` | Checks schema, duplicates, ranges, timestamps, and quality warnings before modelling. |
| `src/smartrec_ai/data/eda.py` | Produces the activity, genre, popularity, rating, and temporal evidence used in the research narrative. |
| `src/smartrec_ai/data/__init__.py` | Package boundary for the data lifecycle. |
| `src/smartrec_ai/features/text.py` | Turns movie metadata into compact TF-IDF/SVD content features for new-item and hybrid paths. |
| `src/smartrec_ai/features/__init__.py` | Package boundary for feature engineering. |
| `src/smartrec_ai/recommenders/base.py` | Defines the common fit/recommend/score/explain/save/load contract every recommender follows. |
| `src/smartrec_ai/recommenders/baselines.py` | Implements random, popularity, trending, category, collaborative, factorisation, and related reference models. |
| `src/smartrec_ai/recommenders/content.py` | Provides metadata-driven similarity for catalogue and cold-start recommendations. |
| `src/smartrec_ai/recommenders/hybrid.py` | Blends collaborative, content, popularity, and recency signals into a measurable hybrid. |
| `src/smartrec_ai/recommenders/cold_start.py` | Handles new users and items without pretending that missing history is personal preference. |
| `src/smartrec_ai/recommenders/sequential.py` | Models interpretable session transitions and next-item behaviour. |
| `src/smartrec_ai/recommenders/neural_cf.py` | Keeps the compact neural collaborative filtering experiment available as an explicit optional path. |
| `src/smartrec_ai/recommenders/neural_sequential.py` | Provides the lightweight sequence-model comparison without hiding its resource boundary. |
| `src/smartrec_ai/recommenders/__init__.py` | Collects the public recommender exports. |
| `src/smartrec_ai/retrieval/index.py` | Supplies exact and optional ANN-compatible candidate search. |
| `src/smartrec_ai/retrieval/two_tower.py` | Trains and evaluates the separate candidate-generation stage rather than confusing it with final ranking. |
| `src/smartrec_ai/retrieval/__init__.py` | Package boundary for retrieval components. |
| `src/smartrec_ai/ranking/features.py` | Builds ranking features from relevance, metadata, recency, context, and exposure signals. |
| `src/smartrec_ai/ranking/ranker.py` | Implements candidate ranking and the CPU-compatible fallback with reportable evaluation. |
| `src/smartrec_ai/ranking/diversity.py` | Applies MMR and exposure-aware list policy while retaining the relevance/diversity trade-off. |
| `src/smartrec_ai/ranking/__init__.py` | Package boundary for ranking and policy control. |
| `src/smartrec_ai/evaluation/metrics.py` | Defines Precision, Recall, MAP, MRR, NDCG, coverage, novelty, exposure, latency, and bootstrap metrics. |
| `src/smartrec_ai/evaluation/evaluator.py` | Runs leakage-aware user and item cohort evaluation and fails fast on invalid recommendation lists. |
| `src/smartrec_ai/evaluation/diversity.py` | Measures intra-list diversity, serendipity, exposure concentration, and related list-level outcomes. |
| `src/smartrec_ai/evaluation/scorecard.py` | Converts executed reports and documentation into the 11-check research evidence gate shown in the dashboard. |
| `src/smartrec_ai/evaluation/__init__.py` | Exports the reusable evaluation and scorecard interfaces. |
| `src/smartrec_ai/explainability/engine.py` | Composes grounded evidence from model contributions, history, transitions, and catalogue metadata. |
| `src/smartrec_ai/explainability/__init__.py` | Package boundary for explanation generation. |
| `src/smartrec_ai/monitoring/health.py` | Maintains bounded recommendation health metrics and visible warning thresholds. |
| `src/smartrec_ai/monitoring/drift.py` | Compares recent feature distributions with the configured reference and reports drift status. |
| `src/smartrec_ai/monitoring/service.py` | Coordinates health, drift, latency, exposure, and error observations for the API. |
| `src/smartrec_ai/monitoring/__init__.py` | Package boundary for monitoring components. |
| `src/smartrec_ai/streaming/events.py` | Defines validated interaction events for feedback and replay. |
| `src/smartrec_ai/streaming/backends.py` | Separates local event state from the optional Redis backend. |
| `src/smartrec_ai/streaming/consumer.py` | Processes events with retry and dead-letter accounting. |
| `src/smartrec_ai/streaming/generator.py` | Generates deterministic synthetic events for local operational experiments. |
| `src/smartrec_ai/streaming/__init__.py` | Package boundary for streaming interfaces. |
| `src/smartrec_ai/tracking/registry.py` | Registers model artifacts with checksums, versions, stages, and promotion metadata. |
| `src/smartrec_ai/tracking/tracker.py` | Records experiment lineage, dataset fingerprints, model metadata, and report artifacts. |
| `src/smartrec_ai/tracking/__init__.py` | Package boundary for experiment tracking and registry exports. |

## Reproducible command scripts

| File | Personalised caption |
|---|---|
| `scripts/download_data.py` | Downloads the source benchmark and records its manifest/checksum boundary. |
| `scripts/create_sample.py` | Creates the bounded deterministic sample used by the CPU reference run. |
| `scripts/validate_data.py` | Runs the configured data validation checks from the command line. |
| `scripts/preprocess.py` | Builds processed interaction and catalogue inputs for modelling. |
| `scripts/generate_eda.py` | Generates EDA plots and summary reports from the validated data. |
| `scripts/train_baselines.py` | Executes the reference baseline suite and writes comparable metrics. |
| `scripts/train_content.py` | Executes the content-feature and metadata similarity experiment. |
| `scripts/train_hybrid.py` | Trains and evaluates the weighted hybrid recommendation path. |
| `scripts/train_two_tower.py` | Executes the candidate-retrieval experiment and candidate-pool evaluation. |
| `scripts/train_ranker.py` | Executes the candidate ranking experiment with explicit negative results when applicable. |
| `scripts/train_sequential.py` | Runs the interpretable session transition experiment. |
| `scripts/train_neural_cf.py` | Runs the optional neural collaborative filtering comparison. |
| `scripts/train_sasrec.py` | Runs the optional compact sequence-model comparison. |
| `scripts/train_diversity.py` | Executes MMR, exposure, sensitivity, and explanation trade-off experiments. |
| `scripts/run_seed_study.py` | Repeats selected baselines across seeds and aggregates stability intervals. |
| `scripts/track_experiment.py` | Logs an executed report/model pair into the local lineage store. |
| `scripts/run_monitoring.py` | Replays the deterministic data boundary to produce monitoring/drift evidence. |
| `scripts/benchmark_api.py` | Measures serving latency, throughput, memory, and configured budget status. |
| `scripts/simulate_stream.py` | Sends deterministic online-style events through the local stream path. |
| `scripts/reproducibility_audit.py` | Verifies expected reports, manifests, runtime pins, and benchmark evidence. |
| `scripts/generate_scorecard.py` | Generates the machine-readable and Markdown research readiness hand-off. |
| `scripts/check_docs.py` | Validates Markdown links and Mermaid fences before a change is published. |
| `scripts/.gitkeep` | Retains the command boundary in minimal checkouts. |

## Research and deployment documentation

| File | Personalised caption |
|---|---|
| `docs/api.md` | Route-by-route API contract with examples, headers, and safety behaviour. |
| `docs/architecture.md` | Explains service ownership, data movement, and replacement boundaries. |
| `docs/content_models.md` | Documents metadata features and content-based recommendation choices. |
| `docs/dashboard.md` | Describes the live user, research, and system dashboard surfaces. |
| `docs/data_pipeline.md` | Captures acquisition, validation, preprocessing, and manifest discipline. |
| `docs/deployment.md` | Gives the API-first deployment and hosted dashboard hand-off. |
| `docs/diagrams.md` | Holds the detailed system and serving diagrams used in presentations. |
| `docs/diversity_and_explainability.md` | Records the MMR trade-off, exposure policy, and grounded explanation evidence. |
| `docs/evaluation.md` | Defines metrics, temporal scope, cohort rules, uncertainty, and interpretation policy. |
| `docs/experiments.md` | Explains tracked runs, model lineage, and repeated-seed stability. |
| `docs/hybrid_and_cold_start.md` | Covers weighted hybrid behaviour and privacy-minimised onboarding. |
| `docs/modelling.md` | Lists the model families and the reason each reference point exists. |
| `docs/monitoring.md` | Documents health, drift, metrics, alerts, and online-state limitations. |
| `docs/performance.md` | Records benchmark methodology and serving-budget interpretation. |
| `docs/ranking.md` | Explains candidate ranking features, labels, and negative results. |
| `docs/reproducibility.md` | Gives the clean-checkout reproduction path and explicit data boundaries. |
| `docs/research_report.md` | The full technical narrative connecting the experiments to research questions. |
| `docs/research_scorecard.md` | Explains the 11-check evidence gate and how to use it in a dissertation. |
| `docs/responsible_ai.md` | Sets retention, consent, exposure, and limitation boundaries without inventing fairness claims. |
| `docs/retrieval.md` | Separates candidate recall from final ranked-list quality. |
| `docs/security.md` | Describes API-key, host, header, request-limit, and threat-model controls. |
| `docs/sequential_models.md` | Explains transition and next-item replay evaluation. |
| `docs/streaming.md` | Describes local replay, event processing, retries, and the Redis replacement path. |
| `infrastructure/README.md` | Marks the future managed infrastructure hand-off for scale. |
| `monitoring/README.md` | Keeps the monitoring ownership boundary visible for an eventual operations package. |
| `pipelines/README.md` | Maps the staged ingestion, preprocessing, feature, training, evaluation, and serving pipeline. |

## Data, models, and executed evidence

| Path or file | Personalised caption |
|---|---|
| `data/manifests/movielens-25m.json` | Source-data manifest and checksum record for the benchmark boundary. |
| `data/sample/movielens-25m/movies.csv` | Bounded movie catalogue used to serve titles and genres in the reference experience. |
| `data/sample/movielens-25m/ratings.csv` | Bounded interaction history used for temporal training and evaluation. |
| `data/sample/movielens-25m/tags.csv` | Bounded metadata context for content features and catalogue explanations. |
| `data/sample/movielens-25m/sample_manifest.json` | Fingerprint and generation facts for the deterministic sample. |
| `models/diversity/mmr_exposure_reranker.pkl` | Trained production-serving MMR/exposure reranker used by the hosted API. |
| `models/registry.example.json` | Example local registry shape for candidate and production model stages. |
| `models/render_registry.json` | Portable Render registry entry with the production model checksum and version. |
| `reports/research_scorecard.json` | Current 11/11 machine-readable evidence result. |
| `reports/research_scorecard.md` | Human-readable research evidence hand-off generated from the same result. |
| `reports/baselines/` | Baseline metrics, comparisons, uncertainty, and reference-model evidence. |
| `reports/content/` | Content-model comparisons and grounded metadata examples. |
| `reports/diversity/` | MMR comparison, sensitivity, exposure, diversity, and explanation outputs. |
| `reports/eda/` | Data-quality summaries, distributions, and long-tail visual evidence. |
| `reports/hybrid/` | Hybrid performance and cold-start evidence. |
| `reports/monitoring/` | Drift and operational monitoring evidence. |
| `reports/multi_seed/` | Per-seed runs, aggregate stability tables, and study narrative. |
| `reports/neural/` | Optional neural recommender comparison artifacts. |
| `reports/performance/` | API benchmark and serving budget evidence. |
| `reports/ranking/` | Ranking metrics and candidate-ranking examples. |
| `reports/retrieval/` | Two-tower candidate recall, latency, and retrieval examples. |
| `reports/sequential/` | Session and next-item replay evidence. |
| `reports/.gitkeep`, `reports/*/.gitkeep` | Preserve report directories before generated evidence is produced. |

## Tests and notebooks

| File | Personalised caption |
|---|---|
| `notebooks/01_data_quality_and_eda.ipynb` | Notebook companion for data validation, distributions, and first research observations. |
| `notebooks/02_content_models.ipynb` | Notebook companion for metadata features and content recommendation exploration. |
| `tests/unit/test_config.py` | Locks configuration inheritance, validation, and environment boundaries. |
| `tests/unit/test_data_validation.py` | Protects schema and data-quality failure behaviour. |
| `tests/unit/test_dashboard.py` | Protects dashboard report provenance, API shaping, and explanation copy. |
| `tests/unit/test_evaluation.py` | Protects metric calculations, evaluator invariants, and uncertainty handling. |
| `tests/unit/test_scorecard.py` | Protects the research evidence gate against missing or malformed artifacts. |
| `tests/unit/test_recommenders.py` | Covers reference recommender contracts and recommendation invariants. |
| `tests/unit/test_content_recommender.py` | Covers metadata-driven similarity and cold-start content paths. |
| `tests/unit/test_hybrid.py` | Covers weighted signal composition and hybrid serving behaviour. |
| `tests/unit/test_neural_recommenders.py` | Covers optional neural recommendation interfaces and fallbacks. |
| `tests/unit/test_sequential.py` | Covers transition learning and session recommendation rules. |
| `tests/unit/test_diversity.py` | Covers list-level MMR, exposure, and diversity policy behaviour. |
| `tests/unit/test_ranking.py` | Covers candidate feature construction and ranker behaviour. |
| `tests/unit/test_two_tower.py` | Covers retrieval training and candidate search boundaries. |
| `tests/unit/test_temporal_split.py` | Prevents future interactions from leaking into training. |
| `tests/unit/test_multi_seed.py` | Protects repeated-seed aggregation and stability reporting. |
| `tests/unit/test_monitoring.py` | Covers health, drift, alert thresholds, and operational snapshots. |
| `tests/unit/test_storage_cache.py` | Covers local profiles, cache semantics, and state boundaries. |
| `tests/unit/test_shared_state.py` | Covers the optional external shared-state adapter boundary. |
| `tests/unit/test_streaming.py` | Covers events, retries, processing, and dead-letter accounting. |
| `tests/unit/test_tracking.py` | Covers experiment tracking, registry checksums, and model stages. |
| `tests/unit/test_reproducibility.py` | Covers seed and artifact reproducibility helpers. |
| `tests/integration/test_health_api.py` | Verifies health, readiness, authentication, and security headers together. |
| `tests/integration/test_recommendation_api.py` | Verifies end-to-end recommendation, feedback, sessions, and catalogue routes. |
| `tests/performance/test_api_performance.py` | Keeps the local API latency budget visible in automated tests. |
| `tests/performance/.gitkeep` | Retains the performance-test boundary for future benchmark cases. |

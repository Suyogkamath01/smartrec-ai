# Experiment tracking and model lineage

Phase 13 makes experiment provenance a first-class artifact. The CPU-compatible default backend writes one JSON document per run under `experiments/runs/` and records:

- run name, immutable run id, status, duration, and UTC timestamps;
- configuration-derived parameters, metrics, tags, dataset checksum, and Git commit when available;
- SHA-256, size, and absolute path for every logged report or model artifact;
- model versions and promotion stages in `models/registry.json`.

The local backend is intentionally inspectable in a code review and works without credentials or a service process. An MLflow adapter is available through the optional `tracking` dependency and is selected with `tracking.backend: mlflow`; it must be pointed at an explicitly managed tracking URI in deployment.

## Reproduce a tracked run

```bash
make track-experiment \
  REPORT=reports/ranking/learning_to_rank.json \
  MODEL=models/sequential/session_sequential.pkl
```

The command only logs existing executed artifacts. It does not invent metrics. Run records can be inspected directly:

```bash
ls experiments/runs/
cat models/registry.json
```

Every registered artifact includes a checksum. A deployment process should verify that checksum before loading a promoted model. Registry stages are deliberately simple (`candidate`, `production`, and `archived`) so that a later MLflow or database-backed registry can replace the storage implementation without changing model-serving interfaces.

## Multi-seed stability study

The CPU demo includes a configuration-driven repeated-seed study for popularity, matrix factorisation, BPR, and ALS:

```bash
make multi-seed
```

The default study uses seeds `42`, `43`, and `44`, holds the temporal split fixed, and writes per-seed runs plus aggregate results under `reports/multi_seed/`. Per-user bootstrap intervals are retained from the evaluator; aggregate seed intervals use a two-sided Student-t interval across independent seeds. These intervals describe stability for the selected demo seeds and are not a substitute for testing on another dataset or a larger seed grid.

## Lineage workflow

```mermaid
flowchart LR
    Config[YAML configuration] --> Run[Tracked run]
    Dataset[Versioned dataset + checksum] --> Run
    Code[Git commit if available] --> Run
    Report[Executed evaluation report] --> Run
    Model[Serialized model artifact] --> Run
    Run --> Registry[JSON model registry]
    Registry --> Promotion[Candidate / production stage]
    Promotion --> Serving[Serving model version]
```

## Research reporting rule

Reports distinguish observed metrics from proposed experiments. The tracker adds provenance; it does not make an experiment statistically valid by itself. Time-based splits, leakage checks, cohort definitions, confidence intervals, and the exact feature configuration remain part of each model report.

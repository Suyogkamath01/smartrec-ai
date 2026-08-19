# SmartRec AI architecture

SmartRec AI is designed as a two-stage recommendation platform:

1. Offline jobs ingest, validate, split, featurise, train, evaluate, and publish versioned artifacts.
2. Online services build a user/session state, retrieve candidates from multiple sources, rank them, diversify the list, and attach signal-grounded explanations.

```mermaid
flowchart LR
    A[MovieLens 25M / optional event data] --> B[Ingestion and validation]
    B --> C[Temporal feature tables]
    C --> D[Retrieval models]
    C --> E[Ranking models]
    D --> F[Model and vector artifacts]
    E --> F
    G[Interaction events] --> H[Profile and session updates]
    G --> S[Local stream / Redis Streams]
    S --> H
    F --> I[FastAPI recommendation service]
    H --> I
    I --> J[Candidate retrieval]
    J --> K[Feature ranking]
    K --> L[MMR and policy reranking]
    L --> M[Recommendations and explanations]
    I --> N[Metrics and drift monitoring]
```

The Phase 10–11 online boundary adds strict Pydantic request contracts, a
model registry loader with deterministic fallback, a thread-safe repository, a
local append-only event log, a replayable event stream, bounded-retry
consumption, online profile/session updates, TTL recommendation caching,
request tracing, rate limiting, and Prometheus instrumentation. The default
repository and stream are single-process by design; PostgreSQL, Redis, and
Kafka/Redpanda are the production replacement boundaries documented in
[deployment.md](deployment.md).

The complete architecture visual set—including offline training, online
serving, retrieval/ranking, real-time events, entity relationships, deployment,
and monitoring—is maintained in [diagrams.md](diagrams.md).

## Boundaries

- `src/smartrec_ai`: domain logic and reusable ML components.
- `pipelines/`: orchestration entry points that call domain logic.
- `app/`: transport, request validation, dependencies, and service composition.
- `data/`, `models/`, and `reports/`: generated artifacts, excluded from Git except for directory markers and small demo fixtures.
- `configs/`: versioned experiment and deployment configuration.

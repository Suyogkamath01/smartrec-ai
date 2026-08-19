# SmartRec AI architecture diagrams

These diagrams describe the implemented CPU demo and its documented production
replacement boundaries. They intentionally distinguish offline evidence,
online serving, and optional infrastructure.

## 1. High-level architecture

```mermaid
flowchart TB
    Data[MovieLens / normalized events] --> Quality[Ingestion + validation]
    Quality --> Features[Temporal features + metadata]
    Features --> Training[Retrieval, ranking, sequential training]
    Training --> Artifacts[Versioned models + reports + registry]
    Events[API / simulator events] --> Stream[Local stream or Redis Streams]
    Stream --> State[User profile + session state]
    Artifacts --> Serving[FastAPI serving boundary]
    State --> Serving
    Serving --> Retrieve[Candidate retrieval]
    Retrieve --> Rank[Ranking + diversity reranking]
    Rank --> Explain[Grounded explanations]
    Explain --> Response[Recommendation response]
    Response --> Health[Metrics, drift, feedback]
```

## 2. Offline training pipeline

```mermaid
flowchart LR
    Download[Download + checksum] --> Schema[Schema/data-quality gate]
    Schema --> Split[Per-user temporal split]
    Split --> EDA[EDA + interpretation]
    Split --> FeatureBuild[User/item/context/text features]
    FeatureBuild --> Baselines[Popularity / CF / MF / BPR / ALS]
    FeatureBuild --> Content[TF-IDF / semantic content]
    FeatureBuild --> Retrieval[Two-tower + ANN index]
    FeatureBuild --> Sequential[Session transition model]
    Retrieval --> Candidates[Candidate sets]
    Candidates --> LTR[Grouped learning-to-rank]
    LTR --> Diversity[MMR + exposure reranking]
    Baselines --> Evaluation[Temporal evaluation + bootstrap CIs]
    Content --> Evaluation
    LTR --> Evaluation
    Sequential --> Evaluation
    Diversity --> Evaluation
    Evaluation --> Tracking[Run lineage + registry]
```

## 3. Online serving pipeline

```mermaid
sequenceDiagram
    participant C as Client / dashboard
    participant A as FastAPI
    participant K as TTL cache
    participant M as ModelService
    participant R as Repository + session state
    participant H as Health monitor
    C->>A: GET recommendations(user, context)
    A->>A: Validate, rate-limit, trace, timeout
    A->>K: Read versioned cache key
    alt cache hit
        K-->>A: Ranked response
    else cache miss
        A->>R: Read history and session context
        R-->>M: Profile/context features
        M->>M: Retrieve, rank, diversify, explain
        M-->>K: Store bounded TTL response
        K-->>A: Ranked response
    end
    A->>H: Record latency, exposure, status
    A-->>C: Scores, ranks, explanations, model version
```

## 4. Candidate retrieval and ranking

```mermaid
flowchart LR
    User[User ID + history + context] --> UT[User tower]
    Item[Item ID + metadata + text] --> IT[Item tower]
    UT --> ANN[FAISS / exact ANN search]
    IT --> ANN
    ANN --> Pool[Top-N candidate pool]
    Pool --> RF[Retrieval score + affinity + recency + popularity + context]
    RF --> Ranker[Pairwise CPU ranker / optional LightGBM]
    Ranker --> MMR[MMR relevance-diversity reranker]
    MMR --> API[Ranked, explainable top-K list]
```

## 5. Real-time event pipeline

```mermaid
flowchart LR
    Producer[API / deterministic simulator] --> Validate[Canonical InteractionEvent]
    Validate --> Transport[Local replay stream / Redis Streams]
    Transport --> Consumer[At-least-once consumer]
    Consumer --> Retry[Bounded retry queue]
    Retry -->|success| Apply[Idempotent persistence + profile update]
    Retry -->|exhausted| DLQ[Dead-letter outcome + alert]
    Apply --> Session[Recent session state]
    Apply --> Refresh[Coalesced recommendation refresh]
    Apply --> Monitor[Event throughput + drift features]
```

## 6. Data relationships

```mermaid
erDiagram
    USER ||--o{ INTERACTION : creates
    ITEM ||--o{ INTERACTION : receives
    SESSION ||--o{ INTERACTION : groups
    USER ||--o{ FEEDBACK : submits
    ITEM ||--o{ FEEDBACK : receives
    USER {
        int user_id PK
        string preferred_genres
        datetime created_at
    }
    ITEM {
        int item_id PK
        string title
        string genres
        string text
    }
    SESSION {
        string session_id PK
        int user_id FK
        datetime last_seen
    }
    INTERACTION {
        string event_id PK
        int user_id FK
        int item_id FK
        string event_type
        datetime timestamp
    }
    FEEDBACK {
        string feedback_id PK
        int user_id FK
        int item_id FK
        string feedback_type
        datetime recorded_at
    }
```

The current demo implements this relationship boundary with a thread-safe
process-local repository and JSONL audit log. PostgreSQL is the documented
multi-replica replacement.

## 7. Deployment architecture

```mermaid
flowchart TB
    Browser[User browser] --> Ingress[TLS ingress / API gateway]
    Ingress --> API[FastAPI container]
    Ingress --> Dashboard[Streamlit container]
    API --> Cache[(Redis optional)]
    API --> DB[(PostgreSQL optional)]
    API --> Stream[(Redis Streams / Kafka optional)]
    API --> Artifacts[(Object storage / local model volume)]
    Dashboard --> API
    Prometheus[Prometheus] --> API
    Grafana[Grafana] --> Prometheus
    CI[GitHub Actions] --> Images[API + dashboard images]
    CI --> Security[Bandit + pip-audit]
```

## 8. Monitoring workflow

```mermaid
flowchart TD
    Reference[Time-aware reference window] --> Drift[PSI + KS detector]
    Online[Bounded online feature window] --> Drift
    Requests[API status + latency] --> Health[Recommendation-health monitor]
    Exposure[Returned item IDs] --> Health
    Stream[Consumer errors + dead letters] --> Health
    Drift --> Alerts[Thresholded warning/critical alerts]
    Health --> Alerts
    Alerts --> API[Monitoring endpoints]
    API --> Dashboard[Streamlit system view]
    API --> Metrics[Prometheus exposition]
```

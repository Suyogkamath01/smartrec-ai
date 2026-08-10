# Two-tower retrieval and vector search

Phase 6 adds a scalable candidate-retrieval layer. The implementation is intentionally split from final ranking:

```mermaid
flowchart LR
    History[Chronological user history] --> UserTower[User tower\nID + recency-weighted history]
    Metadata[Item title, genres, tags] --> Text[TF-IDF + truncated SVD]
    ItemID[Item ID] --> ItemTower[Item tower\nID + metadata vector]
    Text --> ItemTower
    UserTower --> Dot[Inner-product similarity]
    ItemTower --> Dot
    Dot --> Index[Exact CPU index or FAISS IndexFlatIP]
    Index --> Candidates[Top-K candidate set]
    Candidates --> Rank[Phase 7 learned ranker]
```

## Model and objective

`TwoTowerRetriever` learns independent user and item ID embeddings. The user tower adds a recency- and rating-weighted mean of interacted item embeddings. The item tower adds a compressed metadata representation built from leakage-aware title, genre, and tag text. Both outputs are L2-normalised before inner-product scoring.

Training uses a deterministic sampled pairwise objective: for each positive interaction, a negative item is sampled outside the user's training history and the model optimises `-log(sigmoid(score(user, positive) - score(user, negative)))`. Ratings below the configured positive threshold are retained for consumption exclusion but are not treated as positive retrieval labels. Training loss is recorded for reproducibility.

## Vector index

`VectorIndex` exposes one interface for two backends:

- `exact`: NumPy inner-product search, always available in the CPU demo;
- `faiss`: optional FAISS `IndexFlatIP`, selected when installed and otherwise downgraded transparently to exact search.

The item vectors are stored alongside the model, so serialization remains reproducible even when FAISS is absent. The requested and actual backend are recorded in the report.

## Executed demo

```bash
make train-two-tower
```

The deterministic demo uses the temporal MovieLens sample, 32-dimensional embeddings, three epochs, two negative samples, and a candidate pool of 50. It evaluates both the final top-10 retrieval list and the candidate pool:

| Evaluation | Recall | NDCG | Hit rate | Coverage | p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Top-10 retrieval | 0.0370 | 0.0504 | 0.2740 | 0.1717 | 1.05 ms |
| Candidate@50 | 0.1281 | 0.0791 | 0.5398 | 0.4407 | 0.93 ms |

The candidate pool is broad and fast, but its top-10 ordering is not competitive with the Phase 3 collaborative baselines. This is not treated as a failure of the two-stage design: the retriever's responsibility is high-recall candidate generation, while Phase 7 will learn a ranking model over candidates. The result does establish a measurable retrieval/latency baseline and exposes the accuracy–coverage trade-off.

## Artifacts

- `reports/retrieval/two_tower.json` — top-10 and candidate@50 metrics, cohort results, latency, training loss, and backend;
- `reports/retrieval/retrieval_comparison.csv` — top-10 comparison with baseline reports;
- `reports/retrieval/two_tower_examples.json` — recommendations, similar items, and explanation;
- `models/retrieval/two_tower.pkl` — serialized two-tower model;
- `models/retrieval/two_tower.index.pkl` — serialized vector index state.

The default demo does not require Torch, FAISS, a GPU, or an external API. Installing the optional `models` extra enables the project's heavier vector and neural ecosystem; the exact fallback remains the reproducibility reference.

# Sequential and session-based recommendation

Phase 8 adds a transparent transition baseline and an executable
SASRec-inspired self-attention model for next-item and live-session
recommendation.

```mermaid
flowchart LR
    Events[Timestamped interaction events] --> Order[Per-user chronological ordering]
    Order --> Suffix[Recent suffix up to max_history]
    Order --> First[Weighted first-order transitions]
    Order --> Second[Second-order suffix transitions]
    Order --> Priors[Recency and popularity priors]
    Suffix --> Score[Session score blend]
    First --> Score
    Second --> Score
    Priors --> Score
    Score --> Exclude[Remove consumed/session items]
    Exclude --> Next[Next-item recommendations]
    Next --> State[Live session update]
    State --> Suffix
```

## Model

`SessionSequentialRecommender` learns:

- first-order transitions from each recent item to later items;
- second-order transitions from a two-item suffix to the next item;
- distance-weighted transition evidence over a configurable horizon;
- exponential recency-weighted item priors;
- global popularity fallback for cold sessions.

Recommendations can be generated from a user's historical suffix, an explicit `session_item_ids` context, or registered live session state. `register_session` and `update_session` provide a small online state interface. Explanations identify whether a recommendation came from a first-order transition, second-order suffix, or cold-session prior.

`SASRecRecommender` uses a bounded causal suffix, learned query/key/value
projections, attention pooling, and sampled pairwise updates. It is a compact
CPU research implementation rather than a full multi-block Transformer. The
transition model remains useful as an interpretable baseline and establishes a
transparent reference for the neural sequence experiment.

## Evaluation

```bash
make train-sequential
make train-sasrec
```

Two complementary evaluations are produced:

1. The standard temporal held-out evaluator treats the train split as user history and compares recommendations with later relevant interactions.
2. The next-item replay evaluator walks each test user's events chronologically, generates recommendations from the current prefix, records hit rate/MRR/NDCG, then updates the live prefix.

On the deterministic demo, 741 users were evaluated by the standard evaluator and 10,122 eligible next-item events were replayed:

| Evaluation | NDCG | Hit rate | MRR | p95 latency |
| --- | ---: | ---: | ---: | ---: |
| Standard temporal @10 | 0.0583 | 0.3104 | 0.1169 | 10.08 ms |
| Live next-item @10 | 0.0457 | 0.0765 | 0.0362 | 10.46 ms |

These metrics use different units of analysis and are not directly interchangeable. The result is a measured sequential baseline, not evidence that transition models dominate the hybrid or collaborative models.

## Artifacts

- `reports/sequential/session_sequential.json` — standard and next-item metrics, transition counts, and cohort results;
- `reports/sequential/session_sequential_examples.json` — user, live-session, cold-session, and explanation examples;
- `reports/sequential/sequential_comparison.csv` — comparison with earlier recommendation reports;
- `models/sequential/session_sequential.pkl` — serialized sequential model.
- `reports/neural/sasrec.json` — executed neural sequence metrics and provenance;
- `models/neural/sasrec.pkl` — serialized SASRec-inspired model.

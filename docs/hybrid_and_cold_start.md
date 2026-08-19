# Hybrid recommendation and cold start

Phase 5 introduces the first multi-source recommendation stage. It combines four independently fitted signals:

| Signal | Role | Default weight |
| --- | --- | ---: |
| Matrix factorisation | Personalised collaborative preference | 0.50 |
| TF-IDF content | Metadata similarity to the user's history | 0.25 |
| Popularity | Robust catalogue prior | 0.15 |
| Trending | Recency-sensitive exploration | 0.10 |

The `HybridRecommender` creates a union of component candidate sets, normalises scores within that candidate set, and blends them with configuration-driven weights. It retains raw, normalised, and weighted per-source contributions for explanations. `minmax` and rank normalisation are supported.

This is a weighted-blending research baseline, not a claim that fixed weights are optimal. The next ranking phase can learn these source combinations from labelled candidate features and compare them against this transparent baseline.

## Cold-start design

New users are represented with an explicit, non-sensitive onboarding profile:

- preferred genres selected by the user;
- optional liked item IDs;
- catalogue popularity and recent-trending priors;
- a configurable exploration blend.

The cold-start score combines semantic similarity (0.50), genre affinity (0.25), and popularity (0.25), then blends in the trending prior using `cold_start_exploration_weight`. Consumed or explicitly liked items are excluded.

New items can be recommended before receiving interactions by transforming their title/genre/tag text into the fitted content space. Semantic similarity contributes 0.80 and popularity contributes 0.20. The same path works with TF-IDF and, when the optional dependency is installed and the encoder is fitted, the Sentence Transformer adapter.

The hybrid training job also evaluates synthetic cold users: test users are
replaced by IDs with no learned history, while their later relevant items
remain targets. The resulting metrics are stored under
`cold_start_evaluation` in `reports/hybrid/hybrid_weighted.json`, separate from
the warm-user temporal evaluation.

## Executed CPU demo

Command:

```bash
make train-hybrid
```

The deterministic demo uses the bounded MovieLens sample, a chronological split, and 741 users with relevant future test interactions. The measured result is:

| Model | NDCG@10 | Recall@10 | Coverage | p95 latency |
| --- | ---: | ---: | ---: | ---: |
| Best baseline: user-user CF | 0.0835 | 0.0731 | 0.0521 | 11.59 ms |
| Weighted hybrid | 0.0856 | 0.0753 | 0.0679 | 80.71 ms |

The hybrid improves the point estimate over the best baseline and increases catalogue coverage, but its bootstrap NDCG interval is `[0.0755, 0.0947]`, overlapping the user-user CF interval `[0.0747, 0.0917]`. No statistically significant improvement is claimed. The higher latency is an expected trade-off from fitting and scoring multiple sources; a production retrieval/ranking phase should reduce candidate-scoring cost.

The report artifacts are:

- `reports/hybrid/hybrid_weighted.json` — metrics, uncertainty, latency, and cohort results;
- `reports/hybrid/hybrid_comparison.csv` — hybrid/baseline comparison;
- `reports/hybrid/cold_start_examples.json` — known-user explanation, onboarding recommendation, and new-item recommendation examples;
- `models/hybrid/hybrid_weighted.pkl` — serialized demo model.

## Reproducibility boundary

The demo is intentionally CPU-compatible and bounded. It is not a full-scale MovieLens 25M hybrid benchmark. Full-scale training should be run as a separately tracked experiment with resource limits, model versioning, and an explicitly recorded configuration.

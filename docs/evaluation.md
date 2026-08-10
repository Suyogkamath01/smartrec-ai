# Offline evaluation

The evaluator consumes a model fitted only on the chronological training split and evaluates against later interactions. Relevant test items are ratings at or above the configured threshold (`4.0` in the demo configuration).

## Metrics

The current evaluator reports:

- Precision@K, Recall@K, MAP@K, MRR, NDCG@K, and Hit Rate@K
- Catalogue coverage, novelty, and long-tail exposure
- p50, p95, and mean recommendation latency
- Sparse, medium, and active user cohorts
- Separate synthetic cold-user evaluation for cold-start-capable models
- Popular-target and long-tail-target relevance cohorts
- Bootstrap confidence intervals for mean NDCG
- Paired per-user bootstrap deltas and two-sided p-values for model comparisons

The evaluator also fails fast if a model returns duplicate items, invalid catalogue IDs, already-consumed items, or out-of-order scores.

## Executed demo comparison

The current run evaluated 741 users with at least one relevant future test item. Results are in [baseline_comparison.md](../reports/baselines/baseline_comparison.md) and the machine-readable [CSV](../reports/baselines/baseline_comparison.csv).

The baseline job also writes
`reports/baselines/baseline_statistical_comparison.json`. It compares the
highest-NDCG baseline with each other model on the intersection of evaluated
users, reports a percentile confidence interval for the paired delta, and
records a two-sided bootstrap p-value. This is an uncertainty diagnostic, not
an automatic claim of statistical significance; multiple comparisons and
effect-size practical importance still require interpretation.

The highest demo NDCG@10 was user-user CF at 0.0835, followed by matrix factorisation at 0.0830. This comparison is a measured CPU demo experiment using the bounded sample; it is not presented as a full MovieLens 25M claim.

The Phase 5 weighted hybrid reaches NDCG@10 0.0856 and Recall@10 0.0753 on the same 741-user demo evaluation, with coverage 0.0679 and p95 latency 80.71 ms. Its bootstrap interval overlaps the user-user CF interval, so the point-estimate improvement is not described as statistically significant. Full details and cold-start examples are in [hybrid_and_cold_start.md](hybrid_and_cold_start.md).

The Phase 6 two-tower model is evaluated at both top-10 and candidate@50. Candidate recall@50 is 0.1281 with hit rate 0.5398 and p95 latency 0.93 ms; top-10 NDCG is 0.0504. These are retrieval-stage results, not final ranked-list claims. The lower top-10 relevance motivates the learned ranking stage rather than being hidden by reporting candidate recall alone. Full details are in [retrieval.md](retrieval.md).

Phase 7 evaluates the ranker on the untouched test window after fitting candidate labels from validation. The CPU pairwise fallback reaches NDCG@10 0.0429, below the raw retriever's 0.0504 on this demo. Prior-weight sensitivity and the negative result are recorded in [ranking.md](ranking.md); no improvement is claimed.

Phase 8 adds event-level next-item replay. The sequential model reaches standard temporal NDCG@10 0.0583 and live next-item NDCG 0.0457 over 10,122 eligible events. These are separate evaluation units; details and limitations are documented in [sequential_models.md](sequential_models.md).

Phase 9 measures the accuracy/diversity trade-off. MMR reranking changes NDCG@10 from 0.0583 to 0.0534, while intra-list diversity rises from 0.8328 to 0.8955, serendipity from 0.3920 to 0.4221, and long-tail exposure from 0.0182 to 0.0259. This is a measured multi-objective trade-off, not an unsupported claim of overall improvement. See [diversity_and_explainability.md](diversity_and_explainability.md).

## Interpretation policy

Accuracy is not sufficient for the final platform. Later phases add content, retrieval/ranking, diversity, novelty, serendipity, concentration, fairness-oriented exposure, latency, and ablation analysis. Every result must retain its configuration, dataset manifest, seed, model version, and execution scope.

# Diversity, novelty, exposure, and explainability

Phase 9 adds a post-ranking layer that treats relevance as one objective among several. `DiversityReranker` generates a candidate pool from a base recommender and applies greedy Maximal Marginal Relevance (MMR) with measurable novelty, serendipity, long-tail exposure, and category-balance terms.

## Reranking objective

For each selected item, the reranker combines:

- normalised base relevance;
- redundancy penalty from maximum similarity to already selected items;
- novelty from catalogue self-information;
- a long-tail exposure bonus;
- serendipity from dissimilarity to the user's historical item vectors;
- category caps to prevent a list being dominated by one genre/category.

The MMR parameter is configurable. Lower `mmr_lambda` gives more weight to diversity; higher values preserve relevance. Item metadata is compressed with TF-IDF plus truncated SVD for efficient similarity calculations.

The long-tail and category signals are catalogue-exposure proxies, not protected-attribute fairness claims. MovieLens has no provider identity or protected demographic labels, so the project does not invent such attributes. This is documented as responsible exposure analysis rather than demographic fairness auditing.

## Grounded explanations

Each reranked item returns the base model explanation plus its relevance, redundancy, novelty, long-tail, serendipity, and final reranking contributions. `ExplainabilityEngine` also provides standardized local contributions for the pairwise linear ranker and an optional SHAP adapter when an active tree ranker and the SHAP extra are available. If SHAP is unavailable, the response states why instead of fabricating an explanation.

## Executed trade-off experiment

```bash
make train-diversity
```

The deterministic demo compares the Phase 8 sequential model with MMR/exposure reranking:

| Metric | Base sequential | MMR/exposure |
| --- | ---: | ---: |
| NDCG@10 | 0.0583 | 0.0534 |
| Intra-list diversity | 0.8328 | 0.8955 |
| Serendipity | 0.3920 | 0.4221 |
| Novelty | 9.4953 | 9.6097 |
| Category exposure entropy | 0.8351 | 0.8802 |
| Long-tail exposure | 0.0182 | 0.0259 |
| Top-10 exposure share | 0.3502 | 0.3094 |
| p95 latency | 10.08 ms | 12.00 ms |

The relevance decrease is retained as the central trade-off result; diversity is not claimed to be free. MMR sensitivity produced NDCG@10 values of `0.0493`, `0.0534`, and `0.0559` for lambda values `0.50`, `0.75`, and `0.90`, while intra-list diversity decreased from `0.9137` to `0.8829`. The default `0.75` is a configurable research point, not a universally optimal setting.

## Focused research contribution: adaptive context/exposure reranking

The repository also implements `AdaptiveExposureReranker`, an opt-in research
variant of MMR. Its policy uses only non-sensitive observable signals:

- user-history sparsity lowers the relevance weight to encourage exploration;
- explicit session length changes the exploration pressure;
- historical popularity affinity changes the target long-tail exposure rate;
- a prefix-aware bonus closes the gap between the current slate and that target.

This contribution is disabled in the default serving configuration, so the
original MMR model remains reproducible and backwards-compatible. Enable and
evaluate it through the Phase 9 experiment rather than treating it as a free
accuracy improvement.

The executed deterministic comparison against standard MMR produced:

| Metric | Standard MMR | Adaptive variant |
| --- | ---: | ---: |
| NDCG@10 | 0.053353 | 0.053347 |
| Catalogue coverage | 0.203496 | 0.207241 |
| Novelty | 9.6097 | 9.6342 |
| Long-tail exposure | 0.025911 | 0.029555 |
| Top-10 exposure share | 0.309447 | 0.308367 |

The paired NDCG difference was `-0.0000063`, with bootstrap 95% CI
`[-0.0003385, 0.0003829]` and two-sided p-value `0.9851`. Therefore the
experiment does not claim an accuracy improvement. It does provide a
measurable policy contribution that improves exposure-oriented metrics in this
demo, while preserving the relevance/diversity trade-off honestly.

## Artifacts

- `reports/diversity/diversity_tradeoff.json` — relevance, diversity, exposure, and lambda-sensitivity results;
- `reports/diversity/diversity_examples.json` — grounded reranking explanation and contributions;
- `reports/diversity/diversity_comparison.csv` — base/reranked relevance comparison;
- `models/diversity/mmr_exposure_reranker.pkl` — serialized reranker.
- `models/diversity/adaptive_context_exposure_reranker.pkl` — serialized
  adaptive research variant.

# Multi-seed baseline stability study

This report is generated from executed demo-data runs using seeds `[42, 43, 44]` and models `['popularity', 'matrix_factorization', 'bpr', 'als']`. The temporal train/test split is held fixed across seeds; stochastic model initialisation and optimisation are reseeded for each run.

## Methodology

- Dataset: `movielens-25m` demo track.
- Relevance: ratings at or above `4.0`.
- Maximum evaluated users per run: `300`.
- Per-run uncertainty: bootstrap confidence interval over evaluated users.
- Across-seed uncertainty: two-sided 95% Student-t interval over independent seed means.
- A seed interval describes stability for the selected seeds; it is not evidence of generalisation to other datasets.

## Aggregate results

| model                |   seeds |   NDCG mean | NDCG seed 95% CI   |   NDCG std |   coverage mean |   p95 latency mean (ms) |
|:---------------------|--------:|------------:|:-------------------|-----------:|----------------:|------------------------:|
| popularity           |       3 |     0.0609  | [0.06090, 0.06090] |    0       |         0.00858 |                    8.05 |
| matrix_factorization |       3 |     0.08111 | [0.07815, 0.08407] |    0.00119 |         0.06237 |                    7.96 |
| bpr                  |       3 |     0.0021  | [0.00132, 0.00287] |    0.00031 |         0.28636 |                    8.39 |
| als                  |       3 |     0.04435 | [0.02690, 0.06181] |    0.00703 |         0.12438 |                    9.16 |

## Paired NDCG comparisons against popularity

| comparison                        |   mean NDCG delta | seed 95% CI          |     std |
|:----------------------------------|------------------:|:---------------------|--------:|
| als - popularity                  |          -0.01655 | [-0.03400, 0.00091]  | 0.00703 |
| bpr - popularity                  |          -0.0588  | [-0.05958, -0.05803] | 0.00031 |
| matrix_factorization - popularity |           0.02021 | [0.01725, 0.02317]   | 0.00119 |

## Interpretation policy

- The study does not claim that a higher mean is statistically superior unless the reported interval and paired evidence support that conclusion.
- Results are demo-scope measurements and should not be extrapolated to the full MovieLens 25M benchmark.
- The full per-seed records, provenance, and user-level metrics are stored in the JSON artifact.

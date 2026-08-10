# SmartRec AI: a reproducible hybrid recommendation platform

## 1. Abstract

SmartRec AI is an end-to-end research and engineering platform for studying
recommendation under sparse, temporal, and multi-objective feedback. It combines
collaborative, content, popularity, recency, contextual, sequential, retrieval,
ranking, diversity, explainability, monitoring, and API-serving components. The
default benchmark is a bounded, deterministic MovieLens sample derived from the
MovieLens 25M dataset. The platform reports accuracy together with catalogue
coverage, novelty, long-tail exposure, latency, uncertainty, and operational
health.

The executed demo establishes a leakage-aware temporal evaluation pipeline and
measures both positive and negative findings. For example, the weighted hybrid
reaches NDCG@10 0.0856 on the demo split, while the pairwise ranking stage
reaches 0.0429; the latter is retained as a useful negative result rather than
presented as an improvement. MMR reranking increases diversity and long-tail
exposure while reducing NDCG. These results are demo-scope evidence, not claims
about the full 25M-row dataset or production traffic.

## 2. Introduction

Recommendation systems sit at the intersection of machine learning,
information retrieval, data engineering, product experimentation, and
responsible AI. A useful recommender must retrieve relevant candidates under a
latency budget, rank them for a user and context, avoid repeated consumption,
balance relevance with catalogue health, and expose enough evidence for
debugging and user understanding.

SmartRec AI was designed as a portfolio-scale system rather than a single
notebook. Its research boundary is explicit: native MovieLens ratings and tags
are evaluated separately from simulated click/view/like/save/purchase-style
events because the public dataset does not contain those events.

## 3. Problem definition

Given a user (u), item catalogue (mathcal{I}), interaction history (H_u),
item metadata (m_i), session state (s), and context (c), the system returns
a ranked list (L_{u,c}subsetmathcal{I}). Consumed items are excluded where
history is available. A practical objective is multi-dimensional:

\[
\max \; \mathrm{relevance}(L) + \lambda_d\mathrm{diversity}(L)
 + \lambda_n\mathrm{novelty}(L) + \lambda_l\mathrm{longtail}(L)
\]

subject to valid item IDs, deterministic serving behaviour under fixed seeds,
and an operational latency/error budget. The weights are configurable rather
than treated as universal constants.

## 4. Research questions

1. How much do content, popularity, recency, and context add beyond
   collaborative signals under a chronological split?
2. Can a two-stage retriever/ranker boundary preserve scalable candidate
   generation while making feature contributions inspectable?
3. What relevance–diversity trade-off is introduced by MMR and exposure-aware
   reranking?
4. Which user-activity cohorts and item-popularity strata are most sensitive to
   model choice?
5. Can operational evidence—latency, drift, coverage, and exposure
   concentration—be integrated into the same reproducible workflow as offline
   metrics?

## 5. Related work

The system draws on several established directions: hybrid recommendation,
implicit-feedback pairwise learning, neural collaborative filtering,
session-based modelling, self-attention for sequential recommendation,
two-stage industrial retrieval/ranking, maximum marginal relevance, and local
feature attribution. The implementation uses lightweight CPU baselines as
scientific controls and keeps heavier neural or managed-service extensions
optional.

## 6. Dataset

The selected source is [MovieLens 25M](https://grouplens.org/datasets/movielens/25m/).
It was selected because it has a stable public acquisition path, timestamped
ratings, titles, genres, tags, a clear research-use context, and enough scale to
motivate sparse and long-tail methods. The dataset is described by Harper and
Konstan in [The MovieLens Datasets](https://doi.org/10.1145/2827872).

MovieLens does not contain device, click, purchase, watch-time, or true session
fields. SmartRec AI does not fabricate those fields in the native evaluation.
The event simulator creates a separate, explicitly labelled online track for
testing event schemas, idempotency, consumer retries, profile updates, and
monitoring integration.

## 7. Data preparation

The ingestion path downloads the archive over HTTPS, verifies checksums, safely
extracts files, validates schemas, detects duplicates/orphans/timestamp issues,
and writes a quality report. The modelling path uses per-user chronological
train/validation/test boundaries. Features are fitted on training information
and evaluated on later interactions to reduce temporal leakage.

The reproducible demo uses a bounded sample for CPU execution. The report
artifacts record the evaluated population, configuration, seed, latency, and
uncertainty. A full MovieLens 25M experiment is a separate resource-controlled
run and is not substituted silently for the demo.

## 8. System architecture

The system has an offline plane and an online plane. The offline plane produces
validated data, feature representations, model artifacts, evaluation reports,
checksums, and tracked runs. The online plane loads a configured artifact or a
deterministic fallback, reads profile/session state, generates recommendations,
records events, exposes metrics, and returns grounded explanations.

The complete visual set is in [diagrams.md](diagrams.md), covering high-level,
offline, online, retrieval/ranking, streaming, entity relationships,
deployment, and monitoring views.

## 9. Baseline models

The baseline suite includes random, global popularity, trending, category
popularity, user-user collaborative filtering, item-item collaborative
filtering, truncated-SVD matrix factorisation, Bayesian personalised ranking,
and confidence-weighted ALS. Sparse representations are used where practical.
Each model follows a common recommendation interface and is evaluated with
consumed-item exclusion and sanity checks.

## 10. Advanced models

The executed advanced path includes TF-IDF content modelling, weighted hybrid
recommendation, two-tower retrieval with exact/FAISS-compatible search,
grouped pairwise learning-to-rank, an MLP neural collaborative filter, a
single-head SASRec-inspired attention model, an interpretable sequential
transition model, MMR/exposure reranking, and grounded explanations.

The repository contains optional adapters for Sentence Transformers and
LightGBM, but the default CPU experiment did not execute their heavyweight
paths. The neural models are compact NumPy implementations so they can be
executed in the CPU reference environment. They are research baselines, not
claims of parity with large Transformer stacks. SHAP tree explanations,
Sentence Transformers, and LightGBM remain opt-in paths and are not claimed
as executed in the default environment.

## 11. Candidate retrieval

The two-tower model learns user and item representations with sampled pairwise
updates. The user representation incorporates interaction history and content
signals; the item representation incorporates item identity and metadata. An
ANN-compatible index retrieves a broad candidate pool. Candidate recall is
evaluated separately from final top-K ranking because a retriever and ranker
have different responsibilities.

The demo reports candidate recall@50 of 0.1281, hit rate 0.5398, p95 retrieval
latency 0.93 ms, and top-10 NDCG 0.0504 for the executed two-tower run. These
values describe the bounded experiment and are not production throughput
claims.

## 12. Ranking

The second stage consumes candidate features including retrieval score and rank,
semantic similarity, category affinity, popularity, recency, user activity,
session length, context matching, and long-tail priors. Labels are built from a
later validation window, while the final test window remains untouched.

The default environment selected a deterministic pairwise linear ranker because
LightGBM was not installed. It used 17,200 candidate rows across 344 validation
groups with a 4.55% positive rate. Its demo NDCG@10 was 0.0429, below the raw
retrieval result of 0.0504. This negative result motivates stronger negative
sampling, calibration, and a fully executed LambdaMART comparison.

## 13. Sequential modelling

The executed sequential component is an interpretable higher-order transition
model with first-order and second-order transitions, recency decay, popularity,
and live session state. It supports next-item replay and API session
recommendations.

The standard temporal evaluation reached NDCG@10 0.0583 for the transition
baseline and 0.0088 for the compact SASRec-inspired model. Live next-item
replay reached NDCG 0.0457 over 10,122 eligible events. These metrics use
different units and should not be compared as if they were identical
estimands; the neural model is included as an executed architectural baseline,
not as an unsupported improvement claim.

## 14. Evaluation methodology

The reusable evaluator reports Precision@K, Recall@K, MAP@K, MRR, NDCG@K, Hit
Rate@K, coverage, novelty, long-tail exposure, p50/p95 latency, and cohort
metrics. It rejects duplicate/invalid/already-consumed items and checks score
ordering. Cohorts separate sparse, medium, and active users; additional
long-tail and popular-item slices are available in the generated reports.

Bootstrap confidence intervals are calculated for mean NDCG where configured.
The baseline comparison also uses paired user-level bootstrap deltas with
finite-sample two-sided p-values. Synthetic cold-user evaluation is reported
separately from warm-user evaluation so a cold-start fallback is not credited
with a history it did not receive.
The evaluation is time-aware and reports the number of eligible users rather
than implying that every catalogue user had a valid future target.

## 15. Experimental results

The executed 741-user demo comparison reports:

| Model or stage | NDCG@10 | Other evidence |
| --- | ---: | --- |
| User-user CF | 0.0835 | Highest baseline NDCG in the recorded comparison |
| Matrix factorisation | 0.0830 | Strong latent baseline |
| Weighted hybrid | 0.0856 | Recall@10 0.0753; coverage 0.0679; p95 80.71 ms |
| Two-tower top-10 | 0.0504 | Candidate recall@50 0.1281; p95 0.93 ms |
| Pairwise ranking stage | 0.0429 | Negative result versus raw retrieval order |
| Sequential transition model | 0.0583 | Standard temporal evaluation |
| MMR/exposure reranking | 0.0534 | Diversity-oriented final-list trade-off |

The source-of-truth artifacts are under `reports/`; the table is a concise
summary of executed demo reports and is not a new experiment.

## 16. Ablation studies

The executed ablations include hybrid model comparisons, retrieval-prior
sensitivity, sequential versus baseline comparisons, and MMR lambda sensitivity.
Retrieval-prior sensitivity produced NDCG@10 values of 0.0368, 0.0415, 0.0459,
0.0485, and 0.0504 for prior weights 0.00, 0.25, 0.50, 0.75, and 1.00.

The remaining planned ablations are a fully executed LightGBM ranker, semantic
transformer embeddings versus TF-IDF at equal budgets, context-feature removal,
multiple neural seeds, and event-rich implicit feedback. They are not
represented by fabricated numbers in this report.

## 17. Statistical analysis

The evaluator records bootstrap uncertainty for mean NDCG and the baseline
comparison records paired user-level differences. The documented hybrid point
estimate is higher than the user-user CF baseline, but their confidence
intervals overlap; the project therefore does not claim a statistically
significant improvement. The current paired baseline file is an exploratory
comparison across several models; corrected multiple-comparison procedures and
multiple random seeds remain appropriate for a publication-grade study.

## 18. Diversity and fairness analysis

MMR/exposure reranking changed the recorded demo metrics from base sequential
to reranked output as follows:

| Metric | Base | MMR/exposure |
| --- | ---: | ---: |
| NDCG@10 | 0.0583 | 0.0534 |
| Intra-list diversity | 0.8328 | 0.8955 |
| Serendipity | 0.3920 | 0.4221 |
| Long-tail exposure | 0.0182 | 0.0259 |

The project measures exposure concentration, catalogue coverage, popularity
bias, category balance, and long-tail exposure. It does not claim protected-
attribute fairness because protected attributes are intentionally not collected
for personalisation. Provider-level fairness audits require provider labels and
a justified exposure policy, which are absent from MovieLens.

### Focused originality contribution

To distinguish the engineering platform from a catalogue of standard models,
the project implements an opt-in `AdaptiveExposureReranker`. This variant
adapts the MMR relevance/diversity policy using user-history sparsity, explicit
session length, and historical popularity affinity, then applies a
prefix-aware long-tail exposure target. These signals are non-sensitive and
measurable at serving time. The standard MMR path remains the default.

On the deterministic demo, adaptive reranking changed NDCG@10 from `0.053353`
to `0.053347`, while catalogue coverage changed from `0.203496` to `0.207241`
and long-tail exposure from `0.025911` to `0.029555`. The paired NDCG delta was
`-0.0000063` with bootstrap 95% CI `[-0.0003385, 0.0003829]` and p-value
`0.9851`. This is not evidence of an accuracy gain; it is evidence of a
well-defined, exposure-oriented policy trade-off and a reproducible research
question. A larger dataset, multiple seeds, and online or counterfactual
evaluation would be needed before making a general claim.

## 19. Explainability

Explanations are generated from recorded signals: history similarity, category
affinity, session alignment, popularity, semantic similarity, relevance,
redundancy, novelty, long-tail, and serendipity contributions. The API returns
the primary reason, supporting evidence, contribution score, and raw model
evidence. If an optional SHAP path is unavailable, the system does not pretend
to have calculated SHAP values.

## 20. Engineering implementation

The project uses typed Python modules, Pydantic contracts, dependency-injected
services, configuration inheritance, deterministic seeds, structured logging,
FastAPI, Streamlit, Prometheus-compatible metrics, local JSONL persistence,
replayable event transport, and artifact-backed model loading. The local path
is deliberately dependency-light; PostgreSQL, Redis, Kafka/Redpanda, MLflow,
and object storage are replacement boundaries documented for deployment.

## 21. Monitoring

Phase 13 added PSI/KS drift detection and bounded runtime health windows. The
monitor tracks latency, errors, event throughput, dead letters, catalogue
coverage, top-ten exposure, exposure Gini, invalid item rates, and schema
failures. The executed offline monitoring job reports five alerts on its
time-aware demo split; this is a statistical diagnostic, not a production
incident claim.

Phase 14 measured the local serving path with 50 requests: P95 latency 102.64
ms against a 500 ms budget, throughput 11.06 requests/sec, and peak traced
Python memory 3.55 MB. These figures depend on hardware, model artifact,
in-process client, cache state, and concurrency assumptions.

## 22. Ethical considerations

The system treats engagement-only optimisation as unsafe. Risks include filter
bubbles, popularity feedback loops, manipulation, over-personalisation,
exposure imbalance, privacy leakage, stale profiles, and explanation overclaiming.
Design responses include data minimisation, no protected-attribute profiling,
bounded retention guidance, explicit user feedback, diversity controls,
long-tail measurement, grounded explanations, and operator-visible drift and
concentration alerts. See [responsible_ai.md](responsible_ai.md).

## 23. Limitations

The core dataset is explicit-rating centric and lacks real conversion/session
signals. The demo uses a bounded sample rather than the complete 25M rows.
Transformer text, LightGBM, SHAP, MLflow, PostgreSQL, Redis, and production-scale
distributed load tests are optional or not executed in the default track. The local
repository, cache, monitoring state, and stream are process-local. These are
known boundaries, not hidden claims.

## 24. Future work

Future experiments should add an event-rich public benchmark, compare the
compact neural models against GRU4Rec or a full SASRec implementation, run
LambdaMART and SHAP, calibrate ranking scores,
perform paired statistical tests across multiple seeds, evaluate provider-level
exposure fairness with justified labels, add online/offline counterfactual
evaluation, and validate multi-worker serving with shared state and a real
load-generation harness.

## 25. Conclusion

SmartRec AI demonstrates how recommender research and production engineering
can be treated as one system: leakage-aware data preparation, multiple model
families, a retrieval/ranking boundary, multi-objective reranking,
explainability, reproducible evaluation, event processing, monitoring,
security, and CI. Its strongest academic feature is the separation between
executed evidence, optional infrastructure, and proposed future experiments.

## 26. References

1. Harper, F. M., and Konstan, J. A. “The MovieLens Datasets: History and
   Context.” [ACM DOI](https://doi.org/10.1145/2827872).
2. Rendle, S., Freudenthaler, C., Gantner, Z., and Schmidt-Thieme, L.
   “BPR: Bayesian Personalized Ranking from Implicit Feedback.”
   [arXiv](https://arxiv.org/abs/1205.2618).
3. He, X., Liao, L., Zhang, H., Nie, L., Hu, X., and Chua, T.-S. “Neural
   Collaborative Filtering.” [arXiv](https://arxiv.org/abs/1708.05031).
4. Hidasi, B., et al. “Session-based Recommendations with Recurrent Neural
   Networks.” [arXiv](https://arxiv.org/abs/1511.06939).
5. Kang, W.-C., and McAuley, J. “Self-Attentive Sequential Recommendation.”
   [arXiv](https://arxiv.org/abs/1808.09781).
6. Covington, P., Adams, J., and Sargin, E. “Deep Neural Networks for
   YouTube Recommendations.” [ACM DOI](https://doi.org/10.1145/2959100.2959190).
7. Johnson, J., Douze, M., and Jégou, H. “Billion-scale similarity search with
   GPUs.” [arXiv](https://arxiv.org/abs/1702.08734).
8. Carbonell, J., and Goldstein, J. “The Use of MMR, Diversity-Based Reranking
   for Reordering Documents and Producing Summaries.”
   [CMU publication PDF](https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_Live_Text_Summary.pdf).
9. Lundberg, S. M., and Lee, S.-I. “A Unified Approach to Interpreting Model
   Predictions.” [arXiv](https://arxiv.org/abs/1705.07874).

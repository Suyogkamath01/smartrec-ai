# Research readiness scorecard

Status: **passed**
Evidence coverage: **11/11** checks passed

## Observed evidence

- Baselines evaluated: **9**; eligible users: **741**
- Best recorded baseline: **user_user_cf**, NDCG@10 **0.0835**
- Stability study: **3** seeds across **4** models
- Serving benchmark: p95 **91.69897500009938 ms**, budget status **passed**

## Interpretation boundary

Evidence is valid for the bounded experiment scope, not a full-scale claim.

## Limitations and next experiments

- Offline MovieLens evidence does not establish online user impact or an A/B-test win.
- The hosted Render deployment is single-instance while local state is enabled.
- MovieLens does not contain protected demographic attributes, so exposure metrics are not demographic fairness claims.

- Next: Evaluate on a second event-rich benchmark or an approved first-party interaction sample.
- Next: Run an online interleaving or A/B experiment after privacy and consent review.
- Next: Move shared state and event streaming to managed Redis/PostgreSQL before adding replicas.

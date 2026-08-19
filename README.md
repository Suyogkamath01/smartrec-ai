# 🎬 SmartRec AI

### Explainable Movie Recommendation, Ranking & Responsible Personalisation

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://smartrec-ai-bvwmbcmiv5rpfqvxyjpxxq.streamlit.app/)
[![CI](https://github.com/Suyogkamath01/smartrec-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Suyogkamath01/smartrec-ai/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

**▶️ Try the live app: https://smartrec-ai-bvwmbcmiv5rpfqvxyjpxxq.streamlit.app/**

SmartRec AI recommends movies by combining collaborative signals, catalogue
metadata, session transitions, candidate retrieval, ranking, and list-level
MMR exposure control. Each title carries a plain-language reason explaining
how relevance, novelty, diversity, and catalogue evidence shaped its position.

Built on the **MovieLens 25M** benchmark with a deterministic CPU-compatible
sample for reproducible experiments. The hosted application uses a versioned
FastAPI service and a trained diversity-aware MMR reranker; the repository also
contains the broader offline research pipeline.

---

## Why this project

Recommendation systems are often reduced to one model and one accuracy number.
SmartRec AI treats recommendation as a complete product and research problem:
leakage-safe temporal evaluation, retrieval/ranking boundaries, cold-start
behaviour, explainability, catalogue exposure, operational health, and
reproducibility all remain visible.

The goal is a system that is useful to explore, honest enough to defend in a
master’s dissertation, and structured enough to extend into a larger service.

---

## Headline results

These results come from the deterministic bounded evaluation. They are not
claims about a full-scale MovieLens 25M training run.

| | |
|---|---|
| Eligible evaluation users | **741** users with relevant future interactions |
| Baseline suite | **9** executed recommendation models |
| Best recorded baseline | User-user collaborative filtering, NDCG@10 **0.0835** |
| Weighted hybrid | NDCG@10 **0.0856**, Recall@10 **0.0753**, coverage **0.0679** |
| Sequential model | NDCG@10 **0.0583**, catalogue coverage **0.2030** |
| MMR exposure trade-off | NDCG@10 **0.0583 → 0.0534**; list diversity **0.8328 → 0.8955** |
| API benchmark | Local p95 latency **91.70 ms**, 50 successful requests |
| Research evidence gate | **11/11** scorecard checks passed |

The hybrid and MMR values are from separate experiments. Confidence intervals,
paired comparisons, seed stability, and limitations are retained in the
generated reports rather than hidden behind headline figures.

See the [research readiness scorecard](docs/research_scorecard.md) for the
evidence boundary and the [full research report](docs/research_report.md) for
the postgraduate-style interpretation.

---

## Architecture

```text
MovieLens ratings, titles, genres, and tags
        │
        ▼
validated data → chronological split → feature and catalogue preparation
        │
        ▼
collaborative, content, hybrid, retrieval, and sequential recommenders
        │
        ▼
candidate generation → ranking → MMR / exposure-aware reranking
                                      │
                                      └→ grounded explanations
        ▼
versioned model artifacts and experiment reports
        │
        ▼
FastAPI serving API ← session state, feedback, and replayable events
        │
        ├→ Streamlit user experience
        ├→ research analytics and evidence scorecard
        └→ health, drift, latency, Prometheus, and operational metrics
```

---

## Rigour & responsible-AI extras

- **Leakage-aware evaluation** — chronological train/validation/test splits,
  future-only relevance, user/item cohorts, and bootstrap uncertainty.
- **Model comparison** — popularity, trending, collaborative filtering,
  matrix-factorisation, content, hybrid, two-tower, ranking, neural, and
  session/sequential model families.
- **Cold-start support** — onboarding preferences, catalogue popularity,
  trending signals, and metadata-based recommendations for new users and items.
- **Responsible exposure** — coverage, novelty, long-tail exposure,
  concentration, category balance, serendipity, and list diversity are measured
  alongside relevance.
- **Grounded explanations** — reasons use serving signals and catalogue
  evidence; unavailable evidence is reported rather than invented.
- **Production-shaped serving** — typed FastAPI contracts, API-key protection,
  request limits, trusted hosts, security headers, rate limiting, caching,
  tracing, readiness probes, and Prometheus metrics.
- **Reproducibility** — deterministic data generation, checksums, experiment
  lineage, model registry metadata, repeated seeds, monitoring reports, tests,
  documentation checks, and CI security gates.

---

## Quickstart

```bash
# Create and activate the project environment
python3.11 -m venv .venv
source .venv/bin/activate

# Install the CPU demo, data tooling, and development checks
make install

# Validate the configuration and reproduce the core evidence package
make check
make sample-data
make train-baselines
make train-content
make train-hybrid
make research-scorecard
```

This creates deterministic sample data, model outputs, and reports under
`data/`, `models/`, and `reports/`.

### Run the API and dashboard locally

Install the dashboard dependencies once, then use two terminals:

```bash
python -m pip install -e ".[dashboard]"
make api
make dashboard
```

| Interface | URL |
|---|---|
| Streamlit dashboard | <http://localhost:8501> |
| FastAPI / OpenAPI | <http://localhost:8000/docs> |
| Readiness probe | <http://localhost:8000/ready> |
| Prometheus metrics | <http://localhost:8000/metrics> |

---

## Dashboard pages

1. **User experience** — personalised, session, trending, similar-item,
   feedback, cold-start, and explanation flows.
2. **Research analytics** — baseline comparisons, uncertainty, cohort results,
   MMR sensitivity, data quality, and the 11-check evidence scorecard.
3. **System** — API readiness, active model, stream throughput, cache activity,
   drift, latency, error rate, and operational warnings.

---

## Methodology highlights

- **Temporal split discipline** — models train on earlier interactions and are
  evaluated only against later relevant items. Already-consumed, duplicate,
  invalid, or out-of-order recommendations fail evaluation.
- **Two-stage recommendation** — retrieval creates a broad candidate pool;
  ranking combines collaborative, content, popularity, context, and recency
  features before list-level policy control.
- **Sequential behaviour** — session transitions and next-item replay are
  reported separately from standard user-level recommendation metrics.
- **MMR and exposure control** — relevance, novelty, redundancy, serendipity,
  coverage, and long-tail exposure are evaluated as a measurable trade-off.
- **Operational boundary** — the hosted free-tier deployment is intentionally
  single-instance. Redis/PostgreSQL and a managed event backend are documented
  replacement boundaries before adding replicas or higher traffic.

---

## Repository layout

```text
smartrec-ai/
├── src/smartrec_ai/   reusable data, modelling, evaluation, serving, and MLOps code
├── app/               FastAPI routes, schemas, storage, cache, and metrics
├── dashboards/        Streamlit user, research, and system experience
├── scripts/           reproducible data, training, monitoring, and audit commands
├── configs/           inherited demo, production, and Render configurations
├── data/              manifests, raw/interim/processed boundaries, and sample data
├── models/            versioned serving artifact and model registry metadata
├── reports/           executed metrics, comparisons, monitoring, and audit evidence
├── docs/              architecture, methodology, deployment, and file captions
├── tests/             unit, integration, performance, and operational coverage
├── docker/            separate API and dashboard container definitions
└── .github/workflows/ CI quality, security, documentation, and container checks
```

Every important tracked document and source file has a personalised caption in
the [repository file guide](docs/repository_guide.md), so a reviewer can move
from the project story to the exact implementation file without guessing.

---

## Deployment

SmartRec is deployed as separate API and dashboard services. The public
Streamlit dashboard is an API client and requires the FastAPI service first.

For a public deployment:

1. Use `configs/production.example.yaml` as the production boundary.
2. Set `SMARTREC_API_KEY` in the API host and verify `/health` and `/ready`.
3. Add `SMARTREC_API_URL` and `SMARTREC_API_KEY` to Streamlit Secrets.
4. Move local state to managed Redis/PostgreSQL before adding replicas.

The current live dashboard is connected to the authenticated Render API and
serves the trained `smartrec-mmr-exposure-v1` artifact.

See [deployment](docs/deployment.md), [security](docs/security.md), and
[monitoring](docs/monitoring.md) for the operational hand-off.

---

## Contributors

This project is authored, maintained, documented, and deployed by:

- **Suyog Kamath** — project author and sole contributor.

---

## Licence and dataset terms

The code is released under the [MIT License](LICENSE).

MovieLens data is provided by [GroupLens](https://grouplens.org/datasets/movielens/25m/)
under its dataset terms. Download and use the data in accordance with those
terms.

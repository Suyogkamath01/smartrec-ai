# Dashboard

Phase 12 adds a Streamlit dashboard with three views:

1. **User experience** — user/session/trending recommendations, contextual
   controls, MMR relevance control, grounded explanation evidence, similar-item
   inspection, feedback submission, and cold-start user creation.
2. **Research analytics** — executed model comparisons, confidence intervals,
   coverage/novelty/long-tail metrics, diversity trade-offs, MMR sensitivity,
   cohort results, dataset statistics, and data-quality warnings.
3. **System** — API liveness/readiness, active model/version, event-stream
   throughput, pending events, dead letters, refresh queue, cache hit rate, and
   discovered artifacts.

## Run locally

Start the API in one terminal and the dashboard in another:

```bash
make api
make dashboard
```

Open <http://localhost:8501>. The dashboard reads `SMARTREC_API_URL`, defaulting
to `http://localhost:8000`. Analytics views read generated artifacts under
`reports/`; missing artifacts are shown as unavailable instead of replaced by
placeholder metrics.

The user view loads a deterministic recommendation preview on first render, so
a fresh deployment is immediately usable. The System view
labels low-traffic coverage and exposure measurements as warm-up signals; run
`make stream` or interact with the dashboard before interpreting them as
production health evidence.

The user view also supports category-aware serving, explicit Like feedback,
and an **Explore a fresh mix** action. Category selections are enforced against
catalogue metadata at serving time; fresh-mix requests send the previous list
as an exclusion set so repeated refreshes do not simply repeat the same titles.
Technical identifiers and JSON diagnostics are kept behind developer-only
expanders rather than shown in the primary user experience.

The dashboard uses bordered recommendation cards, readable relevance scores,
human-readable model descriptions, and a product-style hero header. Like
feedback changes to **Liked ✓** in the same interaction so the control does not
require a second click.

## Docker Compose

```bash
docker compose up --build api dashboard
```

The container dashboard uses `http://api:8000` internally and exposes port
8501. Redis is optional and only starts with the `streaming` profile:

```bash
docker compose --profile streaming up --build
```

The dashboard is intentionally a presentation layer. It does not load model
pickles or duplicate recommendation logic; all live recommendations and
feedback go through the FastAPI contract. This keeps experiment artifacts,
model versions, and online responses aligned.

# Deployment and service boundaries

## Local CPU deployment

The default service is intentionally runnable without PostgreSQL, Redis,
Kafka, cloud credentials, or paid APIs:

```bash
make install
make api
# or
docker compose up --build api
```

The container does not require local sample or trained artifacts. A clean clone
still starts because the API fits a deterministic
popularity fallback and exposes the fallback version in `/ready`.

The API and dashboard images run as a non-root `smartrec` user. Compose adds
`no-new-privileges`, drops Linux capabilities, and uses an explicit health
check. Production deployments should set `project.environment: production`
and provide `SMARTREC_API_KEY` (or set `security.require_api_key: true`), then
add TLS, network policy, and resource limits appropriate to the environment.

## Public Streamlit deployment

The public dashboard is a client of the API; it is not a self-contained model
server. Deploy the API image to a public container host first, then create a
Streamlit Community Cloud application from `dashboards/streamlit_app.py` on the
`main` branch. Streamlit Cloud should install the root `requirements.txt` and
receive the API origin as a secret:

```toml
SMARTREC_API_URL = "https://<public-api-host>"
```

Never point a hosted dashboard at `http://localhost:8000`. For a public service,
use the production configuration boundary, an API key, TLS at the ingress, and
shared state before describing the deployment as horizontally scalable. The
repository intentionally does not publish a fake hosted URL: the final URL is
assigned by the hosting provider after the owner links the GitHub repository and
configures its secrets.

The shared-state production profile is configured in
`configs/production.example.yaml`. It uses Redis for recommendation caching,
distributed fixed-window admission control, and Redis Streams transport while
preserving the same service interfaces as the local demo. Start the dependency
locally with:

```bash
docker compose --profile production up redis
```

The production profile is intentionally an example rather than a claim that a
model artifact or secret exists. Promote a registered artifact, set
`SMARTREC_CONFIG=configs/production.example.yaml` and `SMARTREC_API_KEY`, then
run the API image under an ingress with TLS and network policy.

## Runtime configuration

Configuration is YAML-first and inherited through `configs/demo.yaml` and
`configs/base.yaml`. The operational API fields are:

```yaml
api:
  request_timeout_ms: 500
  max_request_bytes: 1048576
  rate_limit_per_minute: 120
  cache_ttl_seconds: 30
  model_version: demo-mmr-exposure-v1
  model_artifact: models/diversity/mmr_exposure_reranker.pkl
  persist_events: true
```

Do not commit credentials. `.env.example` documents names reserved for the
PostgreSQL, Redis, and MLflow deployment tracks; it is not loaded as a secret
source by the model code.

## Storage responsibilities

| Concern | Phase 10 default | Production replacement |
| --- | --- | --- |
| Users/items/events | Thread-safe in-memory repository | PostgreSQL tables and indexes |
| Event audit/replay | JSONL append log | PostgreSQL/Warehouse plus object storage |
| Online event transport | Bounded local replayable stream | Redis Streams consumer groups or Kafka/Redpanda |
| Recommendation cache | In-memory TTL cache | Redis with namespace/versioned keys |
| Model artifacts | Local `models/` artifacts + JSON registry | Object storage + registry metadata |
| Semantic vectors | Serialized model/index artifact | FAISS service or Qdrant/pgvector |

Model version and feature/schema versions should be part of cache keys and
response headers during a multi-replica rollout. A blue/green or canary rollout
should warm the new model cache, compare latency/error/coverage metrics, and
only then shift traffic.

## Security defaults

- CORS is allow-list based and empty by default outside the demo config.
- Request bodies are size-limited and validated with strict Pydantic schemas.
- Request ids are bounded before logging; no authentication tokens or payload
  contents are logged by the middleware.
- The process-local rate limiter is a development safeguard. Production should
  enforce identity-aware quotas at an API gateway and keep the application
  limiter as a second layer.
- Run dependency and image scanning in CI, keep secrets in the deployment
  secret manager, and use TLS at the ingress boundary.

## Readiness and observability

Kubernetes-style probes can use `/health` for liveness and `/ready` for
readiness. `/metrics` exposes request count, latency, errors, recommendation
volume, accepted events, and cache operations. `/metrics/summary` and
`/monitoring/snapshot` are intended for the dashboard and avoid high-cardinality
labels. `/monitoring/drift` reports PSI/KS diagnostics with explicit
insufficient-data states.

The current default repository is single-process. Horizontal scaling is a
documented deployment boundary: move user/session state, event durability, and
cache invalidation to shared services before running multiple API replicas. The
Redis cache and rate limiter are implemented optional adapters; the user/item
repository remains intentionally local until a database-backed repository is
selected and load-tested.

`make docker-build` is the local image-build command. CI also builds both
images on Ubuntu; a local Docker daemon is required for the command. The API
and dashboard images intentionally use separate pinned dependency surfaces:
the dashboard does not install the API's FastAPI/Starlette pin, preventing
Streamlit from receiving an incompatible web-server dependency.

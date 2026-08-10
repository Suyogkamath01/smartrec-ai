# API contract

Phase 10 provides a typed FastAPI serving boundary around the offline model
artifacts. Run it with:

```bash
make api
```

Interactive OpenAPI documentation is available at `http://localhost:8000/docs`.
Every response includes `X-Request-ID` and `X-Model-Version`; clients may send
a bounded `X-Request-ID` for distributed tracing.

## Core resources

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Liveness check |
| GET | `/ready` | Readiness, model, and artifact status |
| POST | `/users` | Create a demographic-free user profile |
| POST | `/items` | Create or update item metadata |
| POST | `/interactions` | Persist a validated behavioural event |
| GET | `/recommendations/{user_id}` | Personalised recommendations |
| GET | `/recommendations/session/{session_id}` | Session-aware recommendations |
| GET | `/similar-items/{item_id}` | Semantic/model-native or metadata neighbours |
| GET | `/explanations/{user_id}/{item_id}` | Grounded model evidence |
| GET | `/trending` | Popularity/trend surface |
| POST | `/feedback` | Persist explicit feedback and invalidate cache |
| GET | `/models` | Active model and discovered registry artifacts |
| GET | `/metrics` | Prometheus exposition format |
| GET | `/metrics/summary` | Low-cardinality JSON operational snapshot |
| GET | `/monitoring/snapshot` | Coverage, concentration, latency, error, and stream-health snapshot |
| GET | `/monitoring/drift` | PSI/KS drift report with sample-size semantics |
| GET | `/stream/status` | Stream, consumer, and refresh-queue health |
| POST | `/stream/process` | Drain asynchronous stream events |

## Example flow

```bash
curl -s -X POST http://localhost:8000/users \
  -H 'Content-Type: application/json' \
  -d '{"user_id": 100001, "preferred_genres": ["drama"]}'

curl -s -X POST http://localhost:8000/items \
  -H 'Content-Type: application/json' \
  -d '{"item_id": 900001, "title": "A new catalogue item", "genres": ["drama"]}'

curl -s -X POST http://localhost:8000/interactions \
  -H 'Content-Type: application/json' \
  -d '{"user_id": 100001, "item_id": 900001, "event_type": "like", "session_id": "s-1"}'

curl -s 'http://localhost:8000/recommendations/100001?k=5&device=mobile&hour=19&diversity_lambda=0.75'
curl -s 'http://localhost:8000/recommendations/session/s-1?k=5'
curl -s 'http://localhost:8000/explanations/100001/900001'
curl -s 'http://localhost:8000/monitoring/snapshot'
curl -s 'http://localhost:8000/monitoring/drift'
curl -s 'http://localhost:8000/stream/status'
```

A recommendation contains a stable item id, rank, score, metadata, model
version, and explanation. Explanation evidence is taken from the model’s
signals (for example MMR relevance, redundancy, novelty, and long-tail
contribution) plus registered item metadata; the service does not invent
natural-language reasons for unknown signals.

The `/ready` response also reports `shared_state_backend` and
`streaming_backend`, making an accidental use of local process state visible
before a deployment is horizontally scaled.

## Validation and operational safeguards

- Pydantic schemas reject unknown fields, invalid ids, malformed timestamps,
  overlong text, invalid event types, and invalid context ranges.
- The middleware rejects requests above `api.max_request_bytes`, applies the
  configured fixed-window rate limit (local or Redis-backed), enforces a
  request timeout, emits structured errors, and attaches trace/model headers.
- Recommendation responses are cached with a configurable TTL. Interaction and
  feedback events invalidate affected user/session keys. The default is a
  bounded local cache; the optional Redis adapter provides shared keys for
  multi-replica deployments.
- Accepted events are appended to `data/interim/api_events.jsonl` by default.
  Set `api.persist_events: false` for a stateless demo.
- Monitoring state is bounded and process-local by default. The API returns
  `insufficient_data` when a drift window is too small rather than turning
  missing observations into a false stability claim.
- The local repository is thread-safe but process-local. Production replicas
  should replace it with PostgreSQL and Redis using the same service boundary;
  a single in-process cache must not be treated as a distributed consistency
  mechanism. Redis-backed rate limiting is available when
  `storage.shared_state_backend: redis` is selected.

## Model selection

`api.model_artifact` points to the active serialized recommender. The default
demo config uses the verified Phase 9 MMR exposure reranker artifact. If the
artifact is absent, startup fits a deterministic popularity fallback from the
bounded MovieLens sample (or a tiny synthetic frame if no data exists), and
readiness reports the fallback model version explicitly.

# Real-time event streaming

Phase 11 adds a canonical event envelope, deterministic simulation, a
replayable local stream, bounded-retry consumption, online profile/session
updates, and recommendation-refresh triggers.

```mermaid
flowchart LR
    Generator[Deterministic event generator] --> Stream[LocalEventStream / Redis Streams]
    API[POST /interactions] --> Stream
    Stream --> Consumer[At-least-once consumer]
    Consumer --> Validate[Schema + idempotency checks]
    Validate --> Profile[User aggregates and session state]
    Validate --> Cache[Invalidate recommendation cache]
    Validate --> Refresh[Coalesced refresh queue]
    Validate --> Audit[JSONL event audit log]
```

## Local CPU demo

```bash
make stream
# or choose a bounded run explicitly
.venv/bin/python -m scripts.simulate_stream \
  --config configs/demo.yaml --events 1000 --users 100 --seed 42
```

The generator uses a fixed seed, UTC start time, bounded session lengths, and
stable UUID5 event ids. It emits views, clicks, likes, saves, purchases,
watch-time events, and ratings with contextual device/time fields. Re-running
with the same arguments produces the same event payloads.

## Event lifecycle

1. An API or simulator creates a versioned `InteractionEvent`.
2. The event is appended to the configured stream.
3. The consumer applies the event to the repository using the event id as an
   idempotency key.
4. User event-type, item, category, and last-seen aggregates are updated.
5. Session state is updated and affected recommendation cache keys are
   invalidated.
6. A user/session refresh request is coalesced in the refresh queue.
7. Consumer metrics expose processed, retried, failed, and dead-lettered events.

The transport is at-least-once. Idempotent repository writes make retries safe;
poison events are retried according to `streaming.max_retries` and then counted
as dead letters so they cannot block the stream indefinitely. The local backend
keeps a bounded append-only in-memory buffer; the JSONL audit log remains the
replay/audit boundary for the demo process.

## Operational endpoints

- `GET /stream/status` reports backend, offsets, buffered/pending events,
  consumer counts, and pending refresh work.
- `POST /stream/process?max_batches=1000` drains asynchronous events.
- `POST /interactions` publishes and synchronously consumes one event, so its
  `201` response means the event was accepted into online state.

The profile snapshot is deliberately aggregate and demographic-free. It is
available to the service layer for future ranking features without exposing
raw protected attributes.

## Redis Streams adapter

Set the following configuration when a shared local transport is required:

```yaml
streaming:
  backend: redis
  redis_url: redis://redis:6379/0
  stream_name: smartrec:interaction-events
```

Install the optional streaming/service dependencies and start Redis with the
Compose profile:

```bash
pip install -e ".[demo,services,streaming]"
docker compose --profile streaming up --build
```

The Redis adapter uses `XADD` and `XREAD`; the application consumer offset is
kept in process for the demo. A multi-replica production deployment should
move offsets and ownership to Redis consumer groups or Kafka/Redpanda, add
dead-letter storage, and use an external schema registry where required.

# Infrastructure boundary

The repository ships a CPU demo deployment in `docker-compose.yml` with an
API, dashboard, and optional Redis profile. The default service deliberately
uses process-local state so it can run without credentials or external
services. `docs/deployment.md` defines the production replacement boundary:

- PostgreSQL for users, catalogue entities, and interaction history;
- Redis for shared cache and session state;
- Redis Streams, Kafka, or Redpanda for multi-replica event transport;
- object storage plus a registry for immutable model artifacts.

These are explicit interfaces rather than claimed local implementations. CI
validates Compose syntax and builds both images; an actual image build requires
a running Docker daemon.

# Performance engineering and quality gates

Phase 14 treats latency and resource use as measured properties. The local
benchmark uses FastAPI's in-process client, deterministic warm-up, unique
session keys to avoid hiding work behind one cache entry, and `tracemalloc` for
peak Python allocations. It records the model version, iteration count,
throughput, P50/P95/max latency, memory, and the configured P95 budget.

```bash
make benchmark
cat reports/performance/api_benchmark.json
```

The benchmark is evidence for the local CPU demo only. It is not a substitute
for load testing behind a real network, multiple workers, a shared cache, or a
production model artifact. A deployment should repeat it with representative
traffic, concurrency, payload sizes, and hardware.

## Implemented performance controls

- Recommendation responses use version/context-aware TTL keys.
- Cache entries use bounded insertion-order eviction, preventing unbounded
  process memory growth.
- Cache-hit detection avoids redundant statistics lock acquisitions on the hot
  recommendation path.
- The API has request timeouts and a p95 latency warning threshold.
- Performance tests assert valid responses under a conservative local sanity
  budget, while the benchmark reports the configured service objective.
- CI enforces 75% aggregate coverage and runs on Python 3.11 and 3.12.

## Performance-quality flow

```mermaid
flowchart LR
    Code[Source change] --> Static[Ruff / Black / MyPy]
    Static --> Tests[Unit / integration / performance tests]
    Tests --> Coverage[Coverage gate]
    Coverage --> Benchmark[Measured API benchmark]
    Benchmark --> Compose[Compose validation]
    Compose --> Release[Container and deployment review]
```

The generated report must be interpreted together with model version,
candidate-pool size, cache state, and environment. No latency result is
extrapolated to the full MovieLens benchmark or an Internet-scale service.

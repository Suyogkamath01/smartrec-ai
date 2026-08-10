# Monitoring, drift, and recommendation health

SmartRec AI uses two complementary monitoring layers:

1. `DriftDetector` compares a reference window with a current time window. Numeric features use population stability index (PSI) and a two-sample Kolmogorov–Smirnov test; categorical features use PSI. Missingness changes are reported separately. Windows below `monitoring.minimum_window_events` are explicitly marked `insufficient_data` and cannot produce a drift alert.
2. `RecommendationHealthMonitor` keeps bounded in-process windows for catalogue coverage, top-ten exposure concentration, exposure Gini, invalid-item rate, latency percentiles, error rate, event throughput, schema failures, and dead letters.

Thresholds are configuration-driven in `configs/base.yaml`. The default values are warning thresholds, not universal scientific standards; they should be calibrated against traffic volume and business risk before production use.

## Offline drift report

```bash
make monitor
cat reports/monitoring/drift_report.json
```

The job uses a time-ordered 70/30 split of the deterministic MovieLens demo ratings, records the split cutoff, dataset checksum, row counts, features, thresholds, and alert details. It is a reproducible statistical diagnostic, not a claim that production traffic has drifted.

## Runtime endpoints

- `GET /monitoring/snapshot` returns bounded recommendation-health and API/event operational metrics.
- `GET /monitoring/drift` compares online event-derived features with the sample-data reference window. Before enough online events arrive, it returns `insufficient_data`; this is safer than treating an empty sample as stable.
- `GET /metrics` exposes Prometheus counters and histograms for scraping.

The Streamlit System tab displays health status, coverage, exposure concentration, P95 latency, error rate, warnings, and the drift report. Alerts are grounded in measured values and thresholds; no dashboard values are fabricated when an artifact is unavailable.

## Monitoring workflow

```mermaid
flowchart TD
    Events[Validated interaction events] --> Features[Bounded online feature window]
    Features --> Drift[PSI + KS drift detector]
    Requests[API requests] --> Health[Runtime health monitor]
    Recommendations[Returned item ids] --> Health
    Stream[Consumer outcomes] --> Health
    Health --> Alerts[Coverage / concentration / latency / error alerts]
    Drift --> Alerts
    Alerts --> API[Monitoring API]
    API --> Dashboard[Streamlit system view]
    API --> Prometheus[Prometheus scrape endpoint]
```

## Operational limitations

The default service uses bounded in-memory state and therefore resets on process restart. Prometheus scraping, JSONL event persistence, and the offline reports preserve useful evidence, while production deployments should externalise time-series state and alert routing. Redis, PostgreSQL, MLflow, Evidently, Prometheus, and Grafana are documented replacement boundaries rather than hidden requirements for the CPU demo.

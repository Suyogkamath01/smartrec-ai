# Monitoring entrypoints

`src/smartrec_ai/monitoring` contains the runtime health and drift contracts.
`scripts/run_monitoring.py` produces the reproducible offline drift report,
while the API exposes Prometheus text metrics and JSON health/drift snapshots.

The local implementation uses bounded in-memory windows. Production deployment
should export those metrics to Prometheus/Grafana or an equivalent managed
stack and configure alert routing for latency, error rate, schema failures,
catalogue coverage, popularity concentration, and feature drift.

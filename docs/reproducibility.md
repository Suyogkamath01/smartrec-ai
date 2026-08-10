# Reproducibility

The project uses a fixed seed in every checked-in configuration (`42` by default). `smartrec_ai.reproducibility.seed_everything` seeds Python, NumPy, and PyTorch when available. Data download jobs will record source URLs, file sizes, timestamps, and SHA-256 checksums in the data manifest during Phase 2.

## Demo environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
make install
make check
make test
```

The demo configuration is intentionally CPU-compatible and does not require an API key or external service. Core tracking uses the local JSON backend and is reproducible without credentials. `requirements-demo.txt` pins the CPU serving environment for Python 3.11-compatible Docker builds, while `requirements-dashboard.txt` is an independent dashboard environment so Streamlit cannot override the API's FastAPI/Starlette pins. Full retrieval, ranking, MLflow, Evidently, and Redis streaming dependencies remain optional extras; their runtime requirements are documented alongside their respective phases.

For a clean checkout, `make reproduce` first creates the deterministic demo
sample and reruns the CPU training/evaluation jobs before executing the tests,
documentation checks, and reproducibility audit. Large raw archives, full
processed splits, and binary model artifacts remain local build outputs; the
small demo CSV sample and its checksums are intentionally distributable.

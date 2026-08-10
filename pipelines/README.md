# Offline pipeline entrypoints

The phase directories are intentionally separated by responsibility so a
workflow engine can map them to tasks without moving model code into scripts:

| Boundary | Current entrypoint | Output |
| --- | --- | --- |
| ingestion | `scripts/download_data.py` | checksummed raw archive and manifest |
| validation | `scripts/validate_data.py` | data-quality report |
| preprocessing | `scripts/preprocess.py` | leakage-aware temporal splits |
| feature engineering | `scripts/train_content.py`, `scripts/train_two_tower.py` | fitted feature/model artifacts |
| training | `scripts/train_*.py` | serialized recommenders and metrics |
| evaluation | `scripts/train_*.py`, `scripts/run_monitoring.py` | comparison, uncertainty, drift reports |
| serving | `app/main.py`, `scripts/benchmark_api.py` | tested FastAPI service and benchmark |

`make reproduce` is the deterministic local orchestrator. The source modules
remain importable and testable; a future Airflow, Prefect, Dagster, or CI
workflow can call the same scripts with an explicit config and artifact root.

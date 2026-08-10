PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
CONFIG ?= configs/demo.yaml
REPORT ?= reports/ranking/learning_to_rank.json
MODEL ?=

.PHONY: install check test lint format typecheck api dashboard stream monitor benchmark security-scan docs-check reproducibility-audit research-scorecard docker-config docker-build track-experiment multi-seed download-data validate-data preprocess eda sample-data train-baselines train-content train-hybrid train-two-tower train-ranker train-sequential train-neural-cf train-sasrec train-diversity phase2 phase3 phase4 phase5 phase6 phase7 phase8 phase9 phase10 phase11 phase12 phase13 phase14 phase15 reproduce clean

install:
	$(PYTHON) -m pip install -e ".[demo,data,dev]"

check:
	$(PYTHON) -m smartrec_ai.cli check --config $(CONFIG)

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src app dashboards tests scripts

format:
	$(PYTHON) -m black src app dashboards tests scripts

typecheck:
	$(PYTHON) -m mypy src app

download-data:
	$(PYTHON) scripts/download_data.py --config $(CONFIG)

validate-data:
	$(PYTHON) scripts/validate_data.py --config $(CONFIG)

preprocess:
	$(PYTHON) scripts/preprocess.py --config $(CONFIG)

eda:
	$(PYTHON) scripts/generate_eda.py --config $(CONFIG)

sample-data:
	$(PYTHON) scripts/create_sample.py --config $(CONFIG)

train-baselines:
	$(PYTHON) scripts/train_baselines.py --config $(CONFIG)

train-content:
	$(PYTHON) scripts/train_content.py --config $(CONFIG)

train-hybrid:
	$(PYTHON) scripts/train_hybrid.py --config $(CONFIG)

train-two-tower:
	$(PYTHON) scripts/train_two_tower.py --config $(CONFIG)

train-ranker:
	$(PYTHON) scripts/train_ranker.py --config $(CONFIG)

train-sequential:
	$(PYTHON) scripts/train_sequential.py --config $(CONFIG)

train-neural-cf:
	$(PYTHON) scripts/train_neural_cf.py --config $(CONFIG)

train-sasrec:
	$(PYTHON) scripts/train_sasrec.py --config $(CONFIG)

train-diversity:
	$(PYTHON) scripts/train_diversity.py --config $(CONFIG)

phase2: download-data validate-data preprocess eda

phase3: sample-data train-baselines

phase4: sample-data train-content

phase5: sample-data train-baselines train-content train-hybrid

phase6: sample-data train-two-tower

phase7: sample-data train-ranker

phase8: sample-data train-sequential train-sasrec

phase9: sample-data train-diversity

phase10: check test

phase11: check stream test

phase12: check test

track-experiment:
	$(PYTHON) -m scripts.track_experiment --config $(CONFIG) --report $(REPORT) $(if $(MODEL),--model $(MODEL),)

multi-seed:
	$(PYTHON) scripts/run_seed_study.py --config $(CONFIG)

monitor:
	$(PYTHON) -m scripts.run_monitoring --config $(CONFIG)

benchmark:
	$(PYTHON) -m scripts.benchmark_api --config $(CONFIG)

security-scan:
	$(PYTHON) -m bandit -q -r src app scripts
	$(PYTHON) -m pip_audit --local

docs-check:
	$(PYTHON) scripts/check_docs.py

reproducibility-audit:
	$(PYTHON) -m scripts.reproducibility_audit --config $(CONFIG)

research-scorecard:
	$(PYTHON) scripts/generate_scorecard.py

docker-config:
	docker compose config --quiet

docker-build:
	docker build --file docker/api.Dockerfile --tag smartrec-ai-api:local .
	docker build --file docker/dashboard.Dockerfile --tag smartrec-ai-dashboard:local .

phase13: check track-experiment monitor test

phase14: check benchmark test lint typecheck security-scan docs-check docker-config

phase15: check docs-check reproducibility-audit research-scorecard test

api:
	$(PYTHON) -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

stream:
	$(PYTHON) -m scripts.simulate_stream --config $(CONFIG) --events 1000 --users 100

dashboard:
	$(PYTHON) -m streamlit run dashboards/streamlit_app.py --server.address 0.0.0.0 --server.port 8501

reproduce: check sample-data train-baselines train-content train-hybrid train-two-tower train-ranker train-sequential train-neural-cf train-sasrec train-diversity monitor benchmark docs-check test reproducibility-audit research-scorecard

clean:
	find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .mypy_cache -o -name .ruff_cache \) -prune -exec rm -rf {} +

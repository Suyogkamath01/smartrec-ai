"""Run the data-quality gate against the extracted MovieLens tables."""

from __future__ import annotations

import argparse
from pathlib import Path

from smartrec_ai.config import load_config
from smartrec_ai.data.validation import validate_movielens_dataset
from smartrec_ai.logging import configure_logging
from smartrec_ai.paths import ProjectPaths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    configure_logging(config.project.log_level)
    paths = ProjectPaths.from_config(config, args.config)
    data_root = paths.raw / config.dataset.name / "extracted"
    report_path = paths.reports / "data_quality_report.json"
    _, report = validate_movielens_dataset(data_root, config, report_path)
    print(report.model_dump_json(indent=2))
    if report.status == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

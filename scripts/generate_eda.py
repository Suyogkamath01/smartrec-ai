"""Generate the validated MovieLens EDA figures and report."""

from __future__ import annotations

import argparse
from pathlib import Path

from smartrec_ai.config import load_config
from smartrec_ai.data.eda import generate_eda_report
from smartrec_ai.data.movielens import load_movielens_tables
from smartrec_ai.data.validation import DataQualityReport, validate_movielens_tables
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
    tables = load_movielens_tables(data_root)
    quality_path = paths.reports / "data_quality_report.json"
    if quality_path.exists():
        quality_report = DataQualityReport.model_validate_json(
            quality_path.read_text(encoding="utf-8")
        )
    else:
        quality_report = validate_movielens_tables(tables, config)
    if quality_report.status == "failed":
        raise SystemExit("Cannot generate EDA from a failed data-quality report")
    report = generate_eda_report(tables, quality_report, config, paths)
    print(f"EDA report written to: {report}")


if __name__ == "__main__":
    main()

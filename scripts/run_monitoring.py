"""Run a time-ordered statistical drift report on the reproducible demo data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from smartrec_ai.config import load_config
from smartrec_ai.monitoring import DriftDetector
from smartrec_ai.paths import ProjectPaths
from smartrec_ai.tracking import dataset_fingerprint


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    user_activity = frame.groupby("userId")["movieId"].transform("size")
    item_activity = frame.groupby("movieId")["userId"].transform("size")
    timestamp = pd.to_datetime(frame["timestamp"], unit="s", utc=True)
    return pd.DataFrame(
        {
            "event_type": "rating",
            "rating": frame["rating"],
            "user_activity": user_activity,
            "item_activity": item_activity,
            "hour": timestamp.dt.hour,
            "day_of_week": timestamp.dt.dayofweek,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    paths = ProjectPaths.from_config(config, args.config)
    data_path = paths.sample / config.dataset.name / "ratings.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Run make sample-data first; missing {data_path}")
    ratings = pd.read_csv(data_path)
    if len(ratings) < config.monitoring.minimum_window_events * 2:
        raise ValueError("At least two monitoring windows are required")
    cutoff = int(np.quantile(ratings["timestamp"].to_numpy(dtype=np.int64), 0.7))
    reference = ratings[ratings["timestamp"] <= cutoff]
    current = ratings[ratings["timestamp"] > cutoff]
    detector = DriftDetector(
        psi_threshold=config.monitoring.drift_psi_threshold,
        ks_pvalue_threshold=config.monitoring.drift_ks_pvalue_threshold,
        minimum_rows=config.monitoring.minimum_window_events,
    )
    report = detector.compare(_features(reference), _features(current))
    report.update(
        {
            "dataset": config.dataset.name,
            "dataset_path": str(data_path.relative_to(paths.root)),
            "dataset_sha256": dataset_fingerprint(data_path),
            "time_split_cutoff_unix": cutoff,
            "reference_interactions": int(len(reference)),
            "current_interactions": int(len(current)),
        }
    )
    output = args.output or paths.reports / "monitoring" / "drift_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {"output": str(output), "status": report["status"], "alerts": len(report["alerts"])},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

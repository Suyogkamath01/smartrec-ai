"""Create chronological train, validation, and test artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from smartrec_ai.config import load_config
from smartrec_ai.data.movielens import load_movielens_tables
from smartrec_ai.data.splitting import persist_temporal_split, temporal_user_last_split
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
    ratings = load_movielens_tables(data_root)["ratings"]
    result = temporal_user_last_split(ratings, config.split)
    manifest_path = persist_temporal_split(result, paths.processed / "splits")
    print(f"Temporal split written to: {manifest_path.parent}")
    print(result.summary)


if __name__ == "__main__":
    main()

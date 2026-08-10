"""Download and manifest the configured public dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from smartrec_ai.config import load_config
from smartrec_ai.data.movielens import download_movielens
from smartrec_ai.logging import configure_logging
from smartrec_ai.paths import ProjectPaths
from smartrec_ai.reproducibility import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    parser.add_argument(
        "--force", action="store_true", help="Redownload and re-extract the archive"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    configure_logging(config.project.log_level)
    seed_everything(config.project.random_seed)
    paths = ProjectPaths.from_config(config, args.config)
    paths.ensure_directories()
    data_root, manifest = download_movielens(config, paths, force=args.force)
    print(f"Dataset extracted to: {data_root}")
    print(f"Archive SHA-256: {manifest.archive_sha256}")


if __name__ == "__main__":
    main()

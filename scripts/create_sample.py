"""Create a deterministic, bounded MovieLens sample from the downloaded benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from smartrec_ai.config import load_config
from smartrec_ai.data.movielens import load_movielens_tables, sha256_file
from smartrec_ai.logging import configure_logging
from smartrec_ai.paths import ProjectPaths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    configure_logging(config.project.log_level)
    paths = ProjectPaths.from_config(config, args.config)
    source_root = paths.raw / config.dataset.name / "extracted"
    tables = load_movielens_tables(source_root)

    user_limit = config.dataset.demo_users or 1_000
    interaction_limit = config.dataset.demo_max_interactions or 100_000
    ratings = tables["ratings"]
    selected_users = sorted(ratings["userId"].unique())[:user_limit]
    sample_ratings = ratings[ratings["userId"].isin(selected_users)].copy()
    sample_ratings = sample_ratings.sort_values(
        ["timestamp", "userId", "movieId"], kind="mergesort"
    ).head(interaction_limit)
    selected_items = set(sample_ratings["movieId"].unique())
    sample_movies = tables["movies"][tables["movies"]["movieId"].isin(selected_items)].copy()
    sample_tags = tables["tags"][
        tables["tags"]["userId"].isin(selected_users)
        & tables["tags"]["movieId"].isin(selected_items)
    ].copy()

    output_dir = paths.sample / config.dataset.name
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "ratings.csv": sample_ratings,
        "movies.csv": sample_movies,
        "tags.csv": sample_tags,
    }
    manifest: dict[str, object] = {
        "dataset": config.dataset.name,
        "source": "derived deterministically from the downloaded archive",
        "random_seed": config.project.random_seed,
        "requested_users": user_limit,
        "requested_max_interactions": interaction_limit,
        "files": {},
    }
    for name, frame in outputs.items():
        path = output_dir / name
        frame.to_csv(path, index=False)
        manifest["files"][name] = {
            "rows": len(frame),
            "sha256": sha256_file(path),
        }
    manifest_path = output_dir / "sample_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Sample data written to: {output_dir}")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

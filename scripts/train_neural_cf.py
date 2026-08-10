"""Train and evaluate the CPU neural collaborative-filtering model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from smartrec_ai.config import load_config
from smartrec_ai.data.movielens import load_movielens_tables
from smartrec_ai.data.splitting import temporal_user_last_split
from smartrec_ai.evaluation.evaluator import evaluate_recommender
from smartrec_ai.logging import configure_logging
from smartrec_ai.paths import ProjectPaths
from smartrec_ai.recommenders import NeuralCFRecommender
from smartrec_ai.reproducibility import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    parser.add_argument("--data-root", type=Path, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    configure_logging(config.project.log_level)
    seed_everything(config.project.random_seed)
    paths = ProjectPaths.from_config(config, args.config)
    data_root = args.data_root or (paths.sample / config.dataset.name)
    ratings = load_movielens_tables(data_root)["ratings"]
    split = temporal_user_last_split(ratings, config.split)
    settings = config.neural_cf
    model = NeuralCFRecommender(
        embedding_dimension=settings.embedding_dimension,
        hidden_dimension=settings.hidden_dimension,
        epochs=settings.epochs,
        negative_samples=settings.negative_samples,
        learning_rate=settings.learning_rate,
        regularization=settings.regularization,
        positive_rating_threshold=settings.positive_rating_threshold,
        max_training_examples=settings.max_training_examples,
        seed=config.project.random_seed,
    ).fit(split.train)
    result = evaluate_recommender(
        model,
        split.train,
        split.test,
        k=config.evaluation.k,
        minimum_relevance_rating=config.evaluation.minimum_relevance_rating,
        max_users=config.evaluation.max_users,
        bootstrap_samples=config.evaluation.bootstrap_samples,
        seed=config.project.random_seed,
        dataset_path=data_root,
        config_path=args.config,
        dataset_name=config.dataset.name,
    )
    report_dir = paths.reports / "neural"
    model_dir = paths.models / "neural"
    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    report = result.to_dict()
    report.update(
        {
            "architecture": "user/item embeddings -> ReLU MLP -> sigmoid interaction probability",
            "embedding_dimension": settings.embedding_dimension,
            "hidden_dimension": settings.hidden_dimension,
            "epochs": settings.epochs,
            "negative_samples": settings.negative_samples,
            "training_loss": model.training_loss,
        }
    )
    (report_dir / "neural_cf.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    model.save(model_dir / "neural_cf.pkl")
    print(json.dumps({"model": model.model_name, **result.metrics}, indent=2))


if __name__ == "__main__":
    main()

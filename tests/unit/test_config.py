from pathlib import Path

from smartrec_ai.config import AppConfig, load_config
from smartrec_ai.paths import ProjectPaths


def test_demo_config_inherits_and_overrides_base() -> None:
    config_path = Path(__file__).parents[2] / "configs" / "demo.yaml"
    config = load_config(config_path)

    assert isinstance(config, AppConfig)
    assert config.project.environment == "demo"
    assert config.dataset.name == "movielens-25m"
    assert config.retrieval.candidate_k == 50
    assert config.features.text_representation == "tfidf"


def test_paths_are_resolved_from_config_location() -> None:
    config_path = Path(__file__).parents[2] / "configs" / "demo.yaml"
    config = load_config(config_path)
    paths = ProjectPaths.from_config(config, config_path)

    assert paths.root == config_path.parents[1]
    assert paths.processed == paths.root / "data" / "processed"

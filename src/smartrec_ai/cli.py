"""Small operational CLI for validating a local SmartRec installation."""

from __future__ import annotations

from pathlib import Path

import typer

from smartrec_ai.config import default_config_path, load_config
from smartrec_ai.logging import configure_logging, get_logger
from smartrec_ai.paths import ProjectPaths
from smartrec_ai.reproducibility import seed_everything

cli = typer.Typer(add_completion=False, no_args_is_help=True)


@cli.command("check")
def check(config_path: Path | None = typer.Option(None, "--config", exists=True)) -> None:
    """Validate configuration and initialise its artifact directories."""

    selected = config_path or default_config_path()
    config = load_config(selected)
    configure_logging(config.project.log_level)
    seed_everything(config.project.random_seed)
    paths = ProjectPaths.from_config(config, selected)
    paths.ensure_directories()
    get_logger(__name__).info(
        "environment_check_passed",
        config=str(selected.resolve()),
        project_root=str(paths.root),
        environment=config.project.environment,
        seed=config.project.random_seed,
    )
    typer.echo(f"SmartRec AI {config.project.name} configuration is valid.")
    typer.echo(f"Project root: {paths.root}")


@cli.command("show-config")
def show_config(config_path: Path | None = typer.Option(None, "--config", exists=True)) -> None:
    """Print the validated configuration as JSON."""

    config = load_config(config_path or default_config_path())
    typer.echo(config.model_dump_json(indent=2))


def main() -> None:
    """CLI entry point."""

    cli()


if __name__ == "__main__":
    main()

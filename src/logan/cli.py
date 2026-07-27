from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from logan.config import load_config
from logan.pipeline import run_experiment

app = typer.Typer(
    name="logan",
    help="Root-cause analysis and state forecasting over incident logs.",
    no_args_is_help=True,
    add_completion=False,
)


@app.command()
def run(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Experiment YAML configuration.",
        ),
    ],
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Replace the configured non-empty run directory after safety checks.",
        ),
    ] = False,
) -> None:
    """Run the configured experiment."""
    try:
        experiment = load_config(config)
        result = run_experiment(experiment, overwrite=overwrite)
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"run complete: {result}")


if __name__ == "__main__":
    app()

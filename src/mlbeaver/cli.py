from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from mlbeaver.config import load_config
from mlbeaver.pipeline import run_experiment
from mlbeaver.storage import execute_reports

app = typer.Typer(
    name="mlb",
    help="ML Beaver JMLC scientific MVP",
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
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Validate discovery, classes, split feasibility, fit count, and runtime estimate.",
        ),
    ] = False,
    resume_from: Annotated[
        str | None,
        typer.Option(
            "--resume-from",
            help="Resume a compatible interrupted run from a named checkpoint.",
        ),
    ] = None,
) -> None:
    """Run the complete preregistered experiment or its read-only preflight."""
    try:
        experiment = load_config(config)
        result = run_experiment(
            experiment,
            overwrite=overwrite,
            dry_run=dry_run,
            resume_from=resume_from,
        )
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if result is not None:
        typer.echo(f"run complete: {result}")


@app.command()
def report(
    run_dir: Annotated[
        Path,
        typer.Option(
            "--run-dir",
            exists=True,
            file_okay=False,
            dir_okay=True,
            readable=True,
            help="Completed run directory.",
        ),
    ],
) -> None:
    """Execute the two artifact-only report notebooks."""
    try:
        outputs = execute_reports(run_dir)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    for output in outputs:
        typer.echo(f"report complete: {output}")


if __name__ == "__main__":
    app()

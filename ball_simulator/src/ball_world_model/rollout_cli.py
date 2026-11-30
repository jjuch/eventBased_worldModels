"""Command line of pose forecasting from simulator states: train-rollout, evaluate-rollout."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich import print

from ball_world_model.evaluation.rollout import evaluate_rollout
from ball_world_model.training.rollout import train_rollout


def register_rollout_commands(app: typer.Typer) -> None:
    @app.command("train-rollout")
    def train_rollout_command(
        config: Annotated[Path, typer.Option("--config", "-c", exists=True, readable=True)],
        output: Annotated[Path, typer.Option("--output", "-o", help="Run folder.")],
    ) -> None:
        """Train a forecasting model on simulator states (no images)."""
        print(f"[green]Best checkpoint:[/green] {train_rollout(config, output)}")

    @app.command("evaluate-rollout")
    def evaluate_rollout_command(
        checkpoint: Annotated[
            list[str], typer.Option("--checkpoint", help="LABEL=path/to/best.pt; repeat.")
        ],
        output: Annotated[Path, typer.Option("--output", "-o")],
        split: Annotated[
            str, typer.Option("--split", help="train, validation, test, or all (with --states).")
        ] = "validation",
        states: Annotated[
            Path | None,
            typer.Option("--states", exists=True, help="Another state dataset (extrapolation)."),
        ] = None,
    ) -> None:
        """Open-loop errors against the horizon, with the references, on identical windows."""
        checkpoints = {}
        for entry in checkpoint:
            label, separator, path = entry.partition("=")
            if not separator or label in checkpoints:
                raise typer.BadParameter("Give --checkpoint as unique LABEL=path.")
            checkpoints[label] = Path(path)
        saved = evaluate_rollout(checkpoints, output, split, states)
        print(f"[green]Saved rollout evaluation:[/green] {saved}")

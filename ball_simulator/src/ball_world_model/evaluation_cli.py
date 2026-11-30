from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich import print

from ball_world_model.evaluation import EvaluationSettings, evaluate_kinematic_observer
from ball_world_model.evaluation.attention import compare_backgrounds


def register_evaluation_command(app: typer.Typer) -> None:
    @app.command("evaluate-kinematic")
    def evaluate_kinematic_command(
        checkpoint: Annotated[
            Path,
            typer.Option("--checkpoint", exists=True, file_okay=True, readable=True),
        ],
        config: Annotated[
            Path,
            typer.Option("--config", "-c", exists=True, file_okay=True,readable=True),
        ],
        output: Annotated[
            Path,
            typer.Option("--output", "-o"),
        ] = Path("outputs/evaluation"),
        maximum_test_windows: Annotated[
            int,
            typer.Option("--maximum-test-windows", min=1),
        ] = 2_000,
        trajectory_plots: Annotated[
            int,
            typer.Option("--trajectory-plots", min=0),
        ] = 12,
        seed: Annotated[
            int, 
            typer.Option("--seed"),
        ] = 20260824,
        rendering_config: Annotated[
            Path | None,
            typer.Option("--rendering-config", exists=True, file_okay=True, readable=True, help="rendering.yaml with the camera; enables the rollout overlays on the frames"),
        ] = None,
        ball_radius: Annotated[
            float,
            typer.Option("--ball_radius", min=0.0)
        ] = 0.10,
        split: Annotated[
            str,
            typer.Option("--split", help="train, validation, test, or all.")
        ] = "test",
    ) -> None:
        """Evaluate physical predictions, interventions, and layerwise probes."""
        saved = evaluate_kinematic_observer(
            checkpoint_path=checkpoint,
            training_config_path=config,
            output_directory=output,
            settings=EvaluationSettings(
                maximum_test_windows=maximum_test_windows,
                trajectory_plots=trajectory_plots,
                seed=seed,
                ball_radius=ball_radius,
            ),
            rendering_config_path=rendering_config,
            split=split,
        )
        print(f"[green]Saved observer evaluation:[/green] {saved}")
    @app.command("compare-backgrounds")
    def compare_backgrounds_command(
        checkpoint: Annotated[
            Path,
            typer.Option("--checkpoint", exists=True, file_okay=True, readable=True),
        ],
        data_configs: Annotated[
            list[Path],
            typer.Option(
                "--data-config",
                exists=True,
                help="Effective data.yaml of a dataset; give exactly two (A and B).",
            ),
        ],
        output: Annotated[Path, typer.Option("--output", "-o")],
        split: Annotated[
            str, typer.Option("--split", help="train, validation, test, or all.")
        ] = "test",
        maximum_windows: Annotated[int, typer.Option("--maximum-windows", min=1)] = 2_000,
    ) -> None:
        """Same windows in two datasets that differ only in background: prediction differences."""
        if len(data_configs) != 2:
            raise typer.BadParameter("Give --data-config exactly twice.")
        saved = compare_backgrounds(
            checkpoint, data_configs, output, split=split, maximum_windows=maximum_windows
        )
        print(f"[green]Saved background comparison:[/green] {saved}")

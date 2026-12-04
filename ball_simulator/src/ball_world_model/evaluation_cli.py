from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich import print

from ball_world_model.evaluation import EvaluationSettings, evaluate_kinematic_observer
from ball_world_model.evaluation.attention import compare_backgrounds


def register_evaluation_command(app: typer.Typer) -> None:
    @app.command("trajectory-fit-ceiling")
    def trajectory_fit_ceiling_command(
        checkpoint: Annotated[
            Path, typer.Option("--checkpoint", exists=True, file_okay=True, readable=True,
                               help="trained observer; its estimates are the first guess"),
        ],
        config: Annotated[
            Path, typer.Option("--config", exists=True, help="training config (test split)"),
        ],
        output: Annotated[Path, typer.Option("--output", "-o")],
        held_out_config: Annotated[
            Path | None,
            typer.Option("--held-out-config", exists=True,
                         help="config of a held-out dataset, all its windows"),
        ] = None,
        windows_per_shape: Annotated[int, typer.Option("--windows-per-shape", min=1)] = 60,
        workers: Annotated[int, typer.Option("--workers", min=1)] = 16,
    ) -> None:
        """Accuracy ceiling of fitting one rigid-body trajectory to noisy body points
        (docs/experiments/trajectory_fit_ceiling_plan.md). Resumable: rerun to continue."""
        import logging

        from ball_world_model.evaluation.trajectory_fit import run_ceiling

        output.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(message)s",
            handlers=[logging.FileHandler(output / "run.log"), logging.StreamHandler()])
        configs = {"test": (config, "test")}
        if held_out_config is not None:
            configs["held_out"] = (held_out_config, "all")
        summary = run_ceiling(checkpoint, configs, output, windows_per_shape, workers)
        print(summary.get("decision"))

    @app.command("structure-fit-ceiling")
    def structure_fit_ceiling_command(
        windows: Annotated[
            Path, typer.Option("--windows", exists=True,
                               help="windows.npz written by trajectory-fit-ceiling"),
        ],
        output: Annotated[Path, typer.Option("--output", "-o")],
        workers: Annotated[int, typer.Option("--workers", min=1)] = 16,
    ) -> None:
        """Trajectory fit with the body's points and inertia unknown, on the windows of the
        trajectory-fit ceiling (docs/experiments/structure_fit_plan.md). Resumable."""
        import logging

        from ball_world_model.evaluation.structure_fit import run_structure_ceiling

        output.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(message)s",
            handlers=[logging.FileHandler(output / "run.log"), logging.StreamHandler()])
        summary = run_structure_ceiling(windows, output, workers)
        print(summary.get("decision"), summary.get("recursion"))

    @app.command("structure-prior-test")
    def structure_prior_test_command(
        windows: Annotated[
            Path, typer.Option("--windows", exists=True,
                               help="windows.npz written by trajectory-fit-ceiling"),
        ],
        output: Annotated[Path, typer.Option("--output", "-o")],
        workers: Annotated[int, typer.Option("--workers", min=1)] = 16,
    ) -> None:
        """Recursive fit of an unknown body with priors on its points, and with longer first
        updates (docs/experiments/shape_prior_plan.md). Resumable."""
        import logging

        from ball_world_model.evaluation.structure_fit import run_prior_test

        output.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(message)s",
            handlers=[logging.FileHandler(output / "run.log"), logging.StreamHandler()])
        summary = run_prior_test(windows, output, workers)
        print(summary.get("recursion"))

    @app.command("classical-reference")
    def classical_reference_command(
        windows: Annotated[
            Path, typer.Option("--windows", exists=True,
                               help="windows.npz written by trajectory-fit-ceiling"),
        ],
        datasets: Annotated[
            Path, typer.Option("--datasets", exists=True, file_okay=False,
                               help="workspace folder holding the rendered datasets"),
        ],
        output: Annotated[Path, typer.Option("--output", "-o")],
        workers: Annotated[int, typer.Option("--workers", min=1)] = 16,
    ) -> None:
        """Classical corners followed across frames, split by rigidity and fitted with the body
        unknown: the reference for pass limits (docs/experiments/structure_fit_plan.md)."""
        import logging

        from ball_world_model.evaluation.classical_reference import run_reference

        output.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(message)s",
            handlers=[logging.FileHandler(output / "run.log"), logging.StreamHandler()])
        summary = run_reference(windows, datasets, output, workers)
        print(summary["groups"].get("training_shapes"))

    @app.command("classical-feature-baseline")
    def classical_feature_baseline_command(
        windows: Annotated[
            Path, typer.Option("--windows", exists=True,
                               help="windows.npz written by trajectory-fit-ceiling"),
        ],
        datasets: Annotated[
            Path, typer.Option("--datasets", exists=True, file_okay=False,
                               help="workspace folder holding the rendered datasets"),
        ],
        output: Annotated[Path, typer.Option("--output", "-o")],
    ) -> None:
        """Classical corner and edge detection in the windows' frames, scored against the
        projected true corners and edges (docs/experiments/corner_edge_front_end_design.md)."""
        import logging

        from ball_world_model.evaluation.classical_features import run_baseline

        output.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(message)s",
            handlers=[logging.FileHandler(output / "run.log"), logging.StreamHandler()])
        summary = run_baseline(windows, datasets, output)
        print(summary["training_polyhedra"])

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
            ),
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

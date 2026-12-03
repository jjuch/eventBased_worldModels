"""Lightning wrapper around the SE(3) observer. Dataset construction lives in train_kinematic."""

from __future__ import annotations

import lightning as L
import torch

from ball_world_model.models.observer import SE3ObserverConfig
from ball_world_model.models.recursive_observer import build_observer

from .losses import LossSettings, loss_groups, observer_losses, physical_metrics
from .targets import anchor_window_targets


class SE3ObserverModule(L.LightningModule):
    def __init__(
        self, 
        model_config: dict, 
        loss_config: dict | None = None,
        learning_rate: float = 3.0e-4, 
        weight_decay: float = 5.0e-2,
        gradient_share_every: int = 0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        config = SE3ObserverConfig(**model_config)
        self.model = build_observer(config)
        self.loss_settings = LossSettings(**(loss_config or {}))

    def _log_gradient_shares(self, components: dict[str, torch.Tensor]) -> None:
        """Gradient norm of each loss group on the frame encoder, and its share of their sum."""
        parameters = [p for p in self.model.frame_encoder.parameters() if p.requires_grad]
        norms = {}
        for name, value in loss_groups(components, self.loss_settings).items():
            gradients = torch.autograd.grad(value, parameters, retain_graph=True, allow_unused=True)
            norms[name] = torch.sqrt(sum(
                (g.detach().float().square().sum() for g in gradients if g is not None),
                torch.zeros((), device=self.device)))
        total = sum(norms.values()).clamp_min(1.0e-12)
        logged = {f"train/gradient_norm/{name}": value for name, value in norms.items()}
        logged.update({f"train/gradient_share/{name}": value / total
                       for name, value in norms.items()})
        self.log_dict(logged, on_step=True, on_epoch=False)

    def _step(self, batch: dict[str, torch.Tensor], stage: str) -> torch.Tensor:
        prediction = self.model(
            batch["context_rgb"], batch["context_time"], batch.get("focal_length_px")
        )
        targets = anchor_window_targets(batch, self.loss_settings.rollout_steps)
        total, components = observer_losses(
            prediction,
            targets,
            self.model.scales(),
            self.loss_settings,
        )

        batch_size = len(batch["context_rgb"])
        self.log(f"{stage}/loss", total, prog_bar=True, on_epoch=True, batch_size=batch_size)
        logged = {f"{stage}/loss_{name}": value.detach() for name, value in components.items()}
        metrics = physical_metrics(prediction, targets, image_width=batch["context_rgb"].shape[-1])
        logged.update({f"{stage}/{name}": value for name, value in metrics.items()})
        self.log_dict(logged, on_step=False, on_epoch=True, batch_size=batch_size)
        every = self.hparams.gradient_share_every
        if stage == "train" and every and self.global_step % every == 0:
            self._log_gradient_shares(components)
        return total

    def training_step(self, batch: dict[str, torch.Tensor], batch_index: int) -> torch.Tensor:
        del batch_index
        return self._step(batch, "train")
    
    def validation_step(self, batch: dict[str, torch.Tensor], batch_index: int) -> None:
        del batch_index
        self._step(batch, "validation")

    def test_step(self, batch: dict[str, torch.Tensor], batch_index: int) -> None:
        del batch_index
        self._step(batch, "test")

    def configure_optimizers(self):
        optimiser = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser,
            T_max=max(1, self.trainer.max_epochs),
        )
        return {
            "optimizer": optimiser,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            }
        }

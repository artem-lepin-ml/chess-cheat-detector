from __future__ import annotations

from typing import Tuple

import pytorch_lightning as pl
import torch
import torch.nn as nn


class LogregModule(pl.LightningModule):
    def __init__(
        self,
        input_dim: int,
        *,
        learning_rate: float = 3e-4,
        weight_decay: float = 0.0,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.linear = nn.Linear(input_dim, 1)
        self.loss_function = nn.BCEWithLogitsLoss()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features.to(dtype=torch.float32)).squeeze(-1)

    def training_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor],
        batch_index: int,
    ) -> torch.Tensor:
        del batch_index
        features, labels = batch
        logits = self(features)
        loss = self.loss_function(logits, labels.to(dtype=torch.float32))
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor],
        batch_index: int,
    ) -> torch.Tensor:
        del batch_index
        features, labels = batch
        logits = self(features)
        loss = self.loss_function(logits, labels.to(dtype=torch.float32))
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )

from __future__ import annotations

import json
from pathlib import Path

import hydra
import numpy as np
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

from chess_cheat_detector.config_utils import resolve_path
from chess_cheat_detector.data import (
    XYDataModule,
    load_synthetic_data,
    load_tournament_data,
)
from chess_cheat_detector.evaluation import (
    confusion_matrix_as_list,
    eval_binary,
    pick_threshold_by_f1,
    predict_proba_loader,
    print_confusion_matrix,
)
from chess_cheat_detector.model import LogregModule

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def run_training(config: DictConfig) -> None:
    artifacts_dir = resolve_path(config.train.artifacts_dir)
    checkpoint_dir = artifacts_dir / config.train.checkpoint_dirname
    best_checkpoint_path = artifacts_dir / config.train.checkpoint_name
    threshold_path = artifacts_dir / config.train.threshold_name
    metrics_path = artifacts_dir / config.train.metrics_name
    threshold_grid = np.asarray(config.data.threshold_grid, dtype=np.float32)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    pl.seed_everything(int(config.train.seed), workers=True)
    print("DEVICE:", DEVICE)

    synthetic_data = load_synthetic_data(
        metadata_path=resolve_path(config.data.synthetic.metadata_path),
        human_embeddings_path=resolve_path(config.data.synthetic.human_embeddings_path),
        cheat_embeddings_path=resolve_path(config.data.synthetic.cheat_embeddings_path),
        seed=int(config.train.seed),
        validation_fraction=float(config.data.validation_fraction),
    )

    data_module = XYDataModule(
        synthetic_data.train_dataset,
        synthetic_data.validation_dataset,
        batch_size=int(config.train.batch_size),
        num_workers=int(config.train.num_workers),
    )
    model = LogregModule(
        input_dim=synthetic_data.input_dim,
        learning_rate=float(config.model.learning_rate),
        weight_decay=float(config.model.weight_decay),
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        filename="best_model",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
    )

    trainer = pl.Trainer(
        max_epochs=int(config.train.epochs),
        accelerator="auto",
        devices=1,
        logger=False,
        callbacks=[checkpoint_callback],
        enable_checkpointing=True,
        enable_model_summary=False,
        log_every_n_steps=int(config.train.log_every_n_steps),
    )
    trainer.fit(model, datamodule=data_module)

    best_checkpoint = Path(checkpoint_callback.best_model_path)
    if not best_checkpoint.exists():
        raise FileNotFoundError("Best checkpoint was not created")

    best_model = LogregModule.load_from_checkpoint(str(best_checkpoint))
    best_model = best_model.to(DEVICE)
    best_checkpoint_path.write_bytes(best_checkpoint.read_bytes())

    validation_loader = data_module.val_dataloader()
    validation_probabilities = predict_proba_loader(best_model, validation_loader)
    best_threshold, best_validation_f1 = pick_threshold_by_f1(
        synthetic_data.validation_labels,
        validation_probabilities,
        threshold_grid,
    )
    print("best_threshold:", best_threshold)
    print("best_validation_f1:", best_validation_f1)

    test_loader = DataLoader(
        synthetic_data.test_dataset,
        batch_size=int(config.train.test_batch_size),
        shuffle=False,
        num_workers=int(config.train.num_workers),
        pin_memory=(DEVICE.type == "cuda"),
    )
    test_probabilities = predict_proba_loader(best_model, test_loader)
    test_metrics = eval_binary(
        synthetic_data.test_labels,
        test_probabilities,
        best_threshold,
    )
    print("Synthetic TEST metrics:", test_metrics)
    print_confusion_matrix(
        synthetic_data.test_labels,
        test_probabilities,
        best_threshold,
    )

    tournament_data = load_tournament_data(
        metadata_path=resolve_path(config.data.tournament.metadata_path),
        embeddings_path=resolve_path(config.data.tournament.embeddings_path),
        embeddings_key=str(config.data.tournament.embeddings_key),
    )
    tournament_loader = DataLoader(
        tournament_data.dataset,
        batch_size=int(config.train.test_batch_size),
        shuffle=False,
        num_workers=int(config.train.num_workers),
        pin_memory=(DEVICE.type == "cuda"),
    )
    tournament_probabilities = predict_proba_loader(best_model, tournament_loader)
    tournament_metrics = eval_binary(
        tournament_data.labels,
        tournament_probabilities,
        best_threshold,
    )
    print("Tournament metrics:", tournament_metrics)
    print_confusion_matrix(
        tournament_data.labels,
        tournament_probabilities,
        best_threshold,
    )

    save_json(
        threshold_path,
        {
            "threshold": best_threshold,
            "validation_f1": best_validation_f1,
        },
    )
    save_json(
        metrics_path,
        {
            "synthetic_test_metrics": test_metrics,
            "synthetic_test_confusion_matrix": confusion_matrix_as_list(
                synthetic_data.test_labels,
                test_probabilities,
                best_threshold,
            ),
            "tournament_metrics": tournament_metrics,
            "tournament_confusion_matrix": confusion_matrix_as_list(
                tournament_data.labels,
                tournament_probabilities,
                best_threshold,
            ),
        },
    )


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(config: DictConfig) -> None:
    run_training(config)


if __name__ == "__main__":
    main()

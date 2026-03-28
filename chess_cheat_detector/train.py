from __future__ import annotations

from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from chess_cheat_detector.data import XYDataModule, load_synthetic_data, load_tournament_data
from chess_cheat_detector.evaluation import (
    eval_binary,
    pick_threshold_by_f1,
    predict_proba_loader,
    print_confusion_matrix,
)
from chess_cheat_detector.model import LogregModule

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SYNTH_CSV_PATH = Path("data/raw/synth/synth_metadata.csv")
SYNTH_EMB_HUMAN = Path("data/raw/synth/embs_allie_2500/move_human.npy")
SYNTH_EMB_CHEAT = Path("data/raw/synth/embs_allie_2500/move_stockfish_15.npy")

TOUR_CSV_PATH = Path("data/raw/tourn/tourn_metadata.csv")
TOUR_EMB_NPZ = Path("data/raw/tourn/embs_allie_2500.npz")
TOUR_EMB_KEY = "move_uci"

BATCH_SIZE = 1024
EPOCHS = 10
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.0
VALIDATION_FRACTION = 0.10
THRESHOLD_GRID = np.arange(0.05, 0.95, 0.05)


def main() -> None:
    pl.seed_everything(SEED, workers=True)
    print("DEVICE:", DEVICE)

    synthetic_data = load_synthetic_data(
        metadata_path=SYNTH_CSV_PATH,
        human_embeddings_path=SYNTH_EMB_HUMAN,
        cheat_embeddings_path=SYNTH_EMB_CHEAT,
        seed=SEED,
        validation_fraction=VALIDATION_FRACTION,
    )

    data_module = XYDataModule(
        synthetic_data.train_dataset,
        synthetic_data.validation_dataset,
        batch_size=BATCH_SIZE,
    )
    model = LogregModule(
        input_dim=synthetic_data.input_dim,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    trainer = pl.Trainer(
        max_epochs=EPOCHS,
        accelerator="auto",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        log_every_n_steps=50,
    )
    trainer.fit(model, datamodule=data_module)
    model = model.to(DEVICE)

    validation_loader = data_module.val_dataloader()
    validation_probabilities = predict_proba_loader(model, validation_loader)
    best_threshold, best_validation_f1 = pick_threshold_by_f1(
        synthetic_data.validation_labels,
        validation_probabilities,
        THRESHOLD_GRID,
    )
    print("best_threshold:", best_threshold)
    print("best_validation_f1:", best_validation_f1)

    test_loader = DataLoader(
        synthetic_data.test_dataset,
        batch_size=4096,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )
    test_probabilities = predict_proba_loader(model, test_loader)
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
        metadata_path=TOUR_CSV_PATH,
        embeddings_path=TOUR_EMB_NPZ,
        embeddings_key=TOUR_EMB_KEY,
    )
    tournament_loader = DataLoader(
        tournament_data.dataset,
        batch_size=4096,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )
    tournament_probabilities = predict_proba_loader(model, tournament_loader)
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


if __name__ == "__main__":
    main()

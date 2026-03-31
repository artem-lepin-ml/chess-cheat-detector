from __future__ import annotations

import json
from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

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
from chess_cheat_detector.hyperparameters import (
    ARTIFACTS_DIR,
    BATCH_SIZE,
    BEST_CHECKPOINT_PATH,
    CHECKPOINT_DIR,
    EPOCHS,
    LEARNING_RATE,
    LOG_EVERY_N_STEPS,
    METRICS_PATH,
    NUM_WORKERS,
    SEED,
    SYNTH_CSV_PATH,
    SYNTH_EMB_CHEAT,
    SYNTH_EMB_HUMAN,
    TEST_BATCH_SIZE,
    THRESHOLD_GRID,
    THRESHOLD_PATH,
    TOUR_CSV_PATH,
    TOUR_EMB_KEY,
    TOUR_EMB_NPZ,
    VALIDATION_FRACTION,
    WEIGHT_DECAY,
)
from chess_cheat_detector.model import LogregModule

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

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
        num_workers=NUM_WORKERS,
    )
    model = LogregModule(
        input_dim=synthetic_data.input_dim,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(CHECKPOINT_DIR),
        filename="best_model",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
    )

    trainer = pl.Trainer(
        max_epochs=EPOCHS,
        accelerator="auto",
        devices=1,
        logger=False,
        callbacks=[checkpoint_callback],
        enable_checkpointing=True,
        enable_model_summary=False,
        log_every_n_steps=LOG_EVERY_N_STEPS,
    )
    trainer.fit(model, datamodule=data_module)

    best_checkpoint = Path(checkpoint_callback.best_model_path)
    if not best_checkpoint.exists():
        raise FileNotFoundError("Best checkpoint was not created")

    best_model = LogregModule.load_from_checkpoint(str(best_checkpoint))
    best_model = best_model.to(DEVICE)
    BEST_CHECKPOINT_PATH.write_bytes(best_checkpoint.read_bytes())

    validation_loader = data_module.val_dataloader()
    validation_probabilities = predict_proba_loader(best_model, validation_loader)
    best_threshold, best_validation_f1 = pick_threshold_by_f1(
        synthetic_data.validation_labels,
        validation_probabilities,
        THRESHOLD_GRID,
    )
    print("best_threshold:", best_threshold)
    print("best_validation_f1:", best_validation_f1)

    test_loader = DataLoader(
        synthetic_data.test_dataset,
        batch_size=TEST_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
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
        metadata_path=TOUR_CSV_PATH,
        embeddings_path=TOUR_EMB_NPZ,
        embeddings_key=TOUR_EMB_KEY,
    )
    tournament_loader = DataLoader(
        tournament_data.dataset,
        batch_size=TEST_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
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
        THRESHOLD_PATH,
        {
            "threshold": best_threshold,
            "validation_f1": best_validation_f1,
        },
    )
    save_json(
        METRICS_PATH,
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


if __name__ == "__main__":
    main()

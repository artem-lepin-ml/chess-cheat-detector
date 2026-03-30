from __future__ import annotations

from pathlib import Path

import numpy as np

SEED = 42

SYNTH_CSV_PATH = Path("data/raw/synth/synth_metadata.csv")
SYNTH_EMB_HUMAN = Path("data/raw/synth/embs_allie_2500/move_human.npy")
SYNTH_EMB_CHEAT = Path("data/raw/synth/embs_allie_2500/move_stockfish_15.npy")

TOUR_CSV_PATH = Path("data/raw/tourn/tourn_metadata.csv")
TOUR_EMB_NPZ = Path("data/raw/tourn/embs_allie_2500.npz")
TOUR_EMB_KEY = "move_uci"

ARTIFACTS_DIR = Path("artifacts")
CHECKPOINT_DIR = ARTIFACTS_DIR / "checkpoints"
BEST_CHECKPOINT_PATH = ARTIFACTS_DIR / "best_model.ckpt"
THRESHOLD_PATH = ARTIFACTS_DIR / "threshold.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

BATCH_SIZE = 1024
EPOCHS = 10
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.0
VALIDATION_FRACTION = 0.10
THRESHOLD_GRID = np.arange(0.05, 0.95, 0.05)
TEST_BATCH_SIZE = 4096
NUM_WORKERS = 0
LOG_EVERY_N_STEPS = 50

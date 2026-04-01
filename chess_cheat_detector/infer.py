from __future__ import annotations

import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from chess_cheat_detector.config_utils import resolve_path
from chess_cheat_detector.evaluation import predict_proba_array
from chess_cheat_detector.model import LogregModule


def load_embeddings(input_path: str | Path) -> np.ndarray:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    if path.suffix == ".npy":
        features = np.load(path)
    elif path.suffix == ".json":
        payload = json.loads(path.read_text())
        if isinstance(payload, dict) and "inputs" in payload:
            features = np.asarray(payload["inputs"], dtype=np.float32)
        else:
            features = np.asarray(payload, dtype=np.float32)
    else:
        raise ValueError("Supported input formats: .npy and .json")

    if features.ndim == 1:
        features = features[None, :]
    if features.ndim != 2:
        raise ValueError("Expected a 2D embedding array or a single embedding vector")
    if np.isnan(features).any():
        raise ValueError("Input embeddings contain NaN values")

    return features.astype(np.float32, copy=False)


def load_threshold(threshold_path: str | Path) -> float:
    payload = json.loads(Path(threshold_path).read_text())
    return float(payload["threshold"])


def run_inference(
    *,
    input_path: str | Path,
    checkpoint_path: str | Path,
    threshold_path: str | Path,
    output_path: str | Path | None,
) -> list[dict[str, float | int]]:
    features = load_embeddings(input_path)
    threshold = load_threshold(threshold_path)

    model = LogregModule.load_from_checkpoint(str(checkpoint_path))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    probabilities = predict_proba_array(model, features)
    predictions = [
        {
            "probability": float(probability),
            "label": int(probability >= threshold),
        }
        for probability in probabilities
    ]

    if output_path is not None:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(predictions, indent=2) + "\n")

    return predictions


def run_inference_from_config(config: DictConfig) -> list[dict[str, float | int]]:
    input_path = config.infer.input_path
    if input_path in (None, "null"):
        raise ValueError("Set infer.input_path=... to run inference")

    predictions = run_inference(
        input_path=resolve_path(input_path),
        checkpoint_path=resolve_path(config.infer.checkpoint_path),
        threshold_path=resolve_path(config.infer.threshold_path),
        output_path=(
            resolve_path(config.infer.output_path)
            if config.infer.output_path is not None
            else None
        ),
    )
    print(json.dumps(predictions[:5], indent=2))
    return predictions


@hydra.main(version_base=None, config_path="../configs", config_name="infer")
def main(config: DictConfig) -> None:
    run_inference_from_config(config)


if __name__ == "__main__":
    main()

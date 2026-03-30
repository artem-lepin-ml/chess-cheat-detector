from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import fire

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

    return features.astype(np.float32, copy=False)


def load_threshold(threshold_path: str | Path) -> float:
    payload = json.loads(Path(threshold_path).read_text())
    return float(payload["threshold"])


def run_inference(
    *,
    input_path: str | Path,
    checkpoint_path: str | Path = "artifacts/best_model.ckpt",
    threshold_path: str | Path = "artifacts/threshold.json",
    output_path: str | Path | None = "artifacts/predictions.json",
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


def main(
    input_path: str,
    checkpoint_path: str = "artifacts/best_model.ckpt",
    threshold_path: str = "artifacts/threshold.json",
    output_path: str = "artifacts/predictions.json",
) -> None:
    predictions = run_inference(
        input_path=input_path,
        checkpoint_path=checkpoint_path,
        threshold_path=threshold_path,
        output_path=output_path,
    )
    print(json.dumps(predictions[:5], indent=2))


if __name__ == "__main__":
    fire.Fire(main)

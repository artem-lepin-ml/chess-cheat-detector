from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch.utils.data import DataLoader


@torch.no_grad()
def predict_proba_loader(model: nn.Module, dataloader: DataLoader) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device

    probabilities = []
    for features, _labels in dataloader:
        features = features.to(device=device, dtype=torch.float32, non_blocking=True)
        probabilities.append(torch.sigmoid(model(features)).cpu())

    return torch.cat(probabilities, dim=0).numpy()


@torch.no_grad()
def predict_proba_array(model: nn.Module, features: np.ndarray) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    feature_tensor = torch.as_tensor(features, dtype=torch.float32, device=device)
    probabilities = torch.sigmoid(model(feature_tensor)).detach().cpu().numpy()
    return np.asarray(probabilities, dtype=np.float32)


def pick_threshold_by_f1(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold_grid: np.ndarray,
) -> tuple[float, float]:
    best_threshold = float(threshold_grid[0])
    best_f1 = -1.0

    for threshold in threshold_grid:
        predictions = (probabilities >= threshold).astype(int)
        f1_value = f1_score(labels, predictions)
        if f1_value > best_f1:
            best_f1 = float(f1_value)
            best_threshold = float(threshold)

    return best_threshold, best_f1


def eval_binary(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "acc": float(accuracy_score(labels, predictions)),
        "prec": float(precision_score(labels, predictions, zero_division=0)),
        "rec": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
    }


def confusion_matrix_as_list(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> list[list[int]]:
    matrix = confusion_matrix(labels, (probabilities >= threshold).astype(int))
    return matrix.astype(int).tolist()


def print_confusion_matrix(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> None:
    matrix = confusion_matrix_as_list(labels, probabilities, threshold)
    print("Confusion matrix [[tn, fp],[fn,tp]]:\n", np.asarray(matrix))

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score


def save_loss_curve(
    epochs: list[int],
    train_losses: list[float],
    val_losses: list[float],
    output_path: str | Path,
) -> None:
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, marker="o", label="train_loss")
    plt.plot(epochs, val_losses, marker="o", label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()


def save_threshold_search_plot(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold_grid: np.ndarray,
    output_path: str | Path,
) -> None:
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    f1_scores = [
        f1_score(labels, (probabilities >= threshold).astype(int), zero_division=0)
        for threshold in threshold_grid
    ]

    plt.figure(figsize=(8, 5))
    plt.plot(threshold_grid, f1_scores, marker="o")
    plt.xlabel("Threshold")
    plt.ylabel("F1 score")
    plt.title("Validation Threshold Search")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()


def save_confusion_matrix_plot(
    matrix: list[list[int]],
    output_path: str | Path,
    title: str,
) -> None:
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    matrix_array = np.asarray(matrix, dtype=int)

    plt.figure(figsize=(5, 4))
    plt.imshow(matrix_array, cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks([0, 1], [0, 1])
    plt.yticks([0, 1], [0, 1])

    for row in range(matrix_array.shape[0]):
        for col in range(matrix_array.shape[1]):
            plt.text(
                col,
                row,
                str(matrix_array[row, col]),
                ha="center",
                va="center",
                color="black",
            )

    plt.colorbar()
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()

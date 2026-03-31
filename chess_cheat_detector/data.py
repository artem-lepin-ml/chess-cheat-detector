from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset


def load_npy_matrix(path: str | Path) -> np.ndarray:
    return np.load(Path(path), mmap_mode="r")


def describe_matrix(name: str, matrix: np.ndarray) -> None:
    print(f"{name}: shape={tuple(matrix.shape)}, dtype={matrix.dtype}")


@dataclass
class SyntheticData:
    train_dataset: Dataset
    validation_dataset: Dataset
    test_dataset: Dataset
    train_labels: np.ndarray
    validation_labels: np.ndarray
    test_labels: np.ndarray
    input_dim: int


@dataclass
class TournamentData:
    dataset: Dataset
    labels: np.ndarray


def split_train_val_by_player_per_bin(
    dataframe: pd.DataFrame,
    *,
    split_column: str,
    bin_index_column: str,
    player_column: str,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    split_values = dataframe[split_column].to_numpy()
    is_train = split_values == "train"
    is_test = split_values == "test"
    bin_indices = dataframe[bin_index_column].to_numpy()

    random_generator = np.random.default_rng(seed)
    train_indices = []
    validation_indices = []

    for bin_index in np.unique(bin_indices):
        rows = np.flatnonzero(is_train & (bin_indices == bin_index))
        players = dataframe.loc[rows, player_column].to_numpy()
        unique_players = np.unique(players)

        validation_player_count = max(
            1,
            int(round(validation_fraction * len(unique_players))),
        )
        validation_players = unique_players[
            random_generator.permutation(len(unique_players))[:validation_player_count]
        ]

        is_validation_row = np.isin(players, validation_players)
        validation_indices.append(rows[is_validation_row])
        train_indices.append(rows[~is_validation_row])

    train_indices_array = (
        np.concatenate(train_indices) if train_indices else np.array([], dtype=int)
    )
    validation_indices_array = (
        np.concatenate(validation_indices)
        if validation_indices
        else np.array([], dtype=int)
    )
    test_indices = np.flatnonzero(is_test)

    return train_indices_array, validation_indices_array, test_indices


class RowPairDataset(Dataset):
    """Binary dataset built from matching human and cheat row embeddings."""

    def __init__(
        self,
        human_embeddings: np.ndarray,
        cheat_embeddings: np.ndarray,
        row_indices: np.ndarray,
    ):
        self.human_embeddings = human_embeddings
        self.cheat_embeddings = cheat_embeddings
        self.row_indices = np.asarray(row_indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(2 * len(self.row_indices))

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.float32]:
        pair_count = len(self.row_indices)
        if index < pair_count:
            row_index = int(self.row_indices[index])
            features = self.human_embeddings[row_index]
            label = np.float32(0.0)
        else:
            row_index = int(self.row_indices[index - pair_count])
            features = self.cheat_embeddings[row_index]
            label = np.float32(1.0)
        return features, label


def build_binary_labels(row_indices: np.ndarray) -> np.ndarray:
    sample_count = int(len(row_indices))
    return np.concatenate(
        [
            np.zeros((sample_count,), dtype=np.float32),
            np.ones((sample_count,), dtype=np.float32),
        ],
        axis=0,
    )


class RowsWithLabelsDataset(Dataset):
    def __init__(
        self, embeddings: np.ndarray, row_indices: np.ndarray, labels: np.ndarray
    ):
        self.embeddings = embeddings
        self.row_indices = np.asarray(row_indices, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.float32)

        if len(self.row_indices) != len(self.labels):
            raise ValueError("row_indices and labels must have the same length")

    def __len__(self) -> int:
        return int(len(self.row_indices))

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.float32]:
        row_index = int(self.row_indices[index])
        return self.embeddings[row_index], self.labels[index]


class XYDataModule(pl.LightningDataModule):
    def __init__(
        self,
        train_dataset: Dataset,
        validation_dataset: Dataset,
        *,
        batch_size: int = 1024,
        num_workers: int = 0,
    ):
        super().__init__()
        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage: str | None = None) -> None:
        del stage

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.validation_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )


def load_synthetic_data(
    *,
    metadata_path: str | Path,
    human_embeddings_path: str | Path,
    cheat_embeddings_path: str | Path,
    seed: int,
    validation_fraction: float,
) -> SyntheticData:
    synthetic_dataframe = pd.read_csv(
        metadata_path,
        usecols=["split_by_player", "rating_bin", "player"],
    )
    print(
        "split_by_player counts:",
        synthetic_dataframe["split_by_player"].value_counts().to_dict(),
    )

    human_embeddings = load_npy_matrix(human_embeddings_path)
    cheat_embeddings = load_npy_matrix(cheat_embeddings_path)

    describe_matrix("human_embeddings", human_embeddings)
    describe_matrix("cheat_embeddings", cheat_embeddings)

    if human_embeddings.shape[0] != len(synthetic_dataframe):
        raise ValueError("Human embeddings row count does not match synthetic metadata")
    if cheat_embeddings.shape[0] != len(synthetic_dataframe):
        raise ValueError("Cheat embeddings row count does not match synthetic metadata")
    if human_embeddings.shape[1] != cheat_embeddings.shape[1]:
        raise ValueError("Human and cheat embeddings must have the same embedding dim")

    bin_names = sorted(synthetic_dataframe["rating_bin"].unique().tolist())
    bin_to_index = {bin_name: index for index, bin_name in enumerate(bin_names)}
    synthetic_dataframe["bin_index"] = synthetic_dataframe["rating_bin"].map(
        bin_to_index
    )
    print("Bins:", bin_names)

    train_indices, validation_indices, test_indices = split_train_val_by_player_per_bin(
        synthetic_dataframe,
        split_column="split_by_player",
        bin_index_column="bin_index",
        player_column="player",
        validation_fraction=validation_fraction,
        seed=seed,
    )

    print(
        {
            "train": len(train_indices),
            "validation": len(validation_indices),
            "test": len(test_indices),
        }
    )

    del synthetic_dataframe
    gc.collect()

    train_dataset = RowPairDataset(human_embeddings, cheat_embeddings, train_indices)
    validation_dataset = RowPairDataset(
        human_embeddings,
        cheat_embeddings,
        validation_indices,
    )
    test_dataset = RowPairDataset(human_embeddings, cheat_embeddings, test_indices)

    return SyntheticData(
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        test_dataset=test_dataset,
        train_labels=build_binary_labels(train_indices),
        validation_labels=build_binary_labels(validation_indices),
        test_labels=build_binary_labels(test_indices),
        input_dim=int(human_embeddings.shape[1]),
    )


def load_tournament_data(
    *,
    metadata_path: str | Path,
    embeddings_path: str | Path,
    embeddings_key: str,
) -> TournamentData:
    tournament_dataframe = pd.read_csv(Path(metadata_path))
    print("Tournament rows:", len(tournament_dataframe))
    print(
        "is_used counts:",
        tournament_dataframe["is_used"].value_counts(dropna=False).to_dict(),
    )
    print(tournament_dataframe[["player_elo", "move_label", "is_used"]].head())

    with np.load(Path(embeddings_path)) as tournament_npz:
        tournament_embeddings = tournament_npz[embeddings_key]

    is_used_mask = tournament_dataframe["is_used"].to_numpy() == 1
    tournament_row_indices = np.flatnonzero(is_used_mask)
    tournament_labels = (
        tournament_dataframe.loc[is_used_mask, "move_label"]
        .to_numpy()
        .astype(np.float32, copy=False)
    )

    tournament_dataset = RowsWithLabelsDataset(
        tournament_embeddings,
        tournament_row_indices,
        tournament_labels,
    )
    print("Tournament eligible:", len(tournament_dataset), "rows")
    print(
        "Label distribution:",
        {
            0: int((tournament_labels == 0).sum()),
            1: int((tournament_labels == 1).sum()),
        },
    )

    return TournamentData(dataset=tournament_dataset, labels=tournament_labels)

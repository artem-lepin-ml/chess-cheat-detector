from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from omegaconf import DictConfig
from pytorch_lightning.loggers import MLFlowLogger

from chess_cheat_detector.config_utils import resolve_path, to_plain_dict


def flatten_dict(payload: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in payload.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(flatten_dict(value, full_key))
        else:
            flat[full_key] = value
    return flat


def resolve_tracking_uri(tracking_uri: str) -> str:
    if "://" in tracking_uri:
        return tracking_uri
    return resolve_path(tracking_uri).as_uri()


def build_mlflow_logger(config: DictConfig) -> MLFlowLogger | bool:
    if not bool(config.mlflow.enabled):
        return False

    run_name = config.mlflow.run_name
    if run_name in (None, "null"):
        run_name = None

    return MLFlowLogger(
        experiment_name=str(config.mlflow.experiment_name),
        tracking_uri=resolve_tracking_uri(str(config.mlflow.tracking_uri)),
        run_name=run_name,
        log_model=False,
    )


def get_git_commit_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def log_mlflow_params(logger: MLFlowLogger | bool, config: DictConfig) -> None:
    if not logger:
        return

    parameters = flatten_dict(to_plain_dict(config))
    parameters["git_commit_sha"] = get_git_commit_sha()
    logger.log_hyperparams(parameters)


def log_mlflow_metrics(
    logger: MLFlowLogger | bool,
    metrics: dict[str, float],
) -> None:
    if not logger:
        return

    logger.experiment.log_metrics(logger.run_id, metrics)


def log_mlflow_artifacts(
    logger: MLFlowLogger | bool,
    artifact_paths: list[Path],
) -> None:
    if not logger:
        return

    for artifact_path in artifact_paths:
        if artifact_path.exists():
            logger.experiment.log_artifact(logger.run_id, str(artifact_path))

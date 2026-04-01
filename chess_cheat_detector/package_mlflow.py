from __future__ import annotations

import json
import shutil

import hydra
import mlflow.pyfunc
import pandas as pd
from mlflow.models import infer_signature
from omegaconf import DictConfig

from chess_cheat_detector.config_utils import resolve_path
from chess_cheat_detector.mlflow_pyfunc_model import ChessCheatDetectorPyfuncModel


def package_mlflow_model(config: DictConfig) -> dict[str, str | bool]:
    onnx_path = resolve_path(config.package_mlflow.onnx_path)
    threshold_path = resolve_path(config.package_mlflow.threshold_path)
    output_path = resolve_path(config.package_mlflow.output_path)

    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    if not threshold_path.exists():
        raise FileNotFoundError(f"Threshold file not found: {threshold_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        shutil.rmtree(output_path)

    input_example = pd.DataFrame(
        {
            "embedding": [
                [0.0] * 1024,
                [0.1] * 1024,
            ]
        }
    )
    output_example = pd.DataFrame(
        {
            "probability": [0.5, 0.5],
            "label": [0, 1],
        }
    )

    mlflow.pyfunc.save_model(
        path=str(output_path),
        python_model=ChessCheatDetectorPyfuncModel(),
        artifacts={
            "onnx_model": str(onnx_path),
            "threshold_file": str(threshold_path),
        },
        code_paths=[str(resolve_path("chess_cheat_detector"))],
        input_example=input_example,
        signature=infer_signature(input_example, output_example),
    )

    validation_summary = {
        "model_path": str(output_path),
        "validated": False,
    }

    if bool(config.package_mlflow.validate_after_save):
        loaded_model = mlflow.pyfunc.load_model(str(output_path))
        predictions = loaded_model.predict(input_example)
        if list(predictions.columns) != ["probability", "label"]:
            raise RuntimeError("Unexpected MLflow model output columns")
        validation_summary["validated"] = True
        validation_summary["prediction_rows"] = str(len(predictions))

    print(json.dumps(validation_summary, indent=2))
    return validation_summary


@hydra.main(version_base=None, config_path="../configs", config_name="package_mlflow")
def main(config: DictConfig) -> None:
    package_mlflow_model(config)


if __name__ == "__main__":
    main()

from __future__ import annotations

import fire

from chess_cheat_detector.config_utils import compose_config
from chess_cheat_detector.export_onnx import export_to_onnx
from chess_cheat_detector.infer import run_inference_from_config
from chess_cheat_detector.package_mlflow import package_mlflow_model
from chess_cheat_detector.train import run_training


class Commands:
    def train(self, **overrides: str) -> None:
        config_overrides = [f"{key}={value}" for key, value in overrides.items()]
        config = compose_config("train", config_overrides)
        run_training(config)

    def infer(
        self,
        input_path: str,
        checkpoint_path: str = "artifacts/best_model.ckpt",
        threshold_path: str = "artifacts/threshold.json",
        output_path: str = "artifacts/predictions.json",
    ) -> None:
        config = compose_config(
            "infer",
            [
                f"infer.input_path={input_path}",
                f"infer.checkpoint_path={checkpoint_path}",
                f"infer.threshold_path={threshold_path}",
                f"infer.output_path={output_path}",
            ],
        )
        run_inference_from_config(config)

    def export_onnx(
        self,
        checkpoint_path: str = "artifacts/best_model.ckpt",
        onnx_path: str = "artifacts/model.onnx",
    ) -> None:
        config = compose_config(
            "export",
            [
                f"export.checkpoint_path={checkpoint_path}",
                f"export.onnx_path={onnx_path}",
            ],
        )
        export_to_onnx(config)

    def package_mlflow(
        self,
        onnx_path: str = "artifacts/model.onnx",
        threshold_path: str = "artifacts/threshold.json",
        output_path: str = "artifacts/mlflow_model",
    ) -> None:
        config = compose_config(
            "package_mlflow",
            [
                f"package_mlflow.onnx_path={onnx_path}",
                f"package_mlflow.threshold_path={threshold_path}",
                f"package_mlflow.output_path={output_path}",
            ],
        )
        package_mlflow_model(config)


if __name__ == "__main__":
    fire.Fire(Commands)

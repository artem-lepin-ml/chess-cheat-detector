from __future__ import annotations

import json

import hydra
import numpy as np
import onnx
import onnxruntime as ort
import torch
from omegaconf import DictConfig

from chess_cheat_detector.config_utils import resolve_path
from chess_cheat_detector.model import LogregModule


def export_to_onnx(config: DictConfig) -> dict[str, float | int | str]:
    checkpoint_path = resolve_path(config.export.checkpoint_path)
    onnx_path = resolve_path(config.export.onnx_path)
    sample_batch_size = int(config.export.sample_batch_size)
    opset_version = int(config.export.opset_version)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = LogregModule.load_from_checkpoint(str(checkpoint_path))
    model.eval()
    model.cpu()

    input_dim = int(model.hparams.input_dim)
    sample_input = torch.randn(sample_batch_size, input_dim, dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        sample_input,
        str(onnx_path),
        input_names=["embeddings"],
        output_names=["logits"],
        dynamic_axes={
            "embeddings": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        opset_version=opset_version,
        external_data=False,
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    validation_summary: dict[str, float | int | str] = {
        "onnx_path": str(onnx_path),
        "opset_version": opset_version,
        "sample_batch_size": sample_batch_size,
        "input_dim": input_dim,
    }

    if bool(config.export.validate_with_onnxruntime):
        providers = ["CPUExecutionProvider"]
        session = ort.InferenceSession(str(onnx_path), providers=providers)
        torch_outputs = model(sample_input).detach().cpu().numpy().astype(np.float32)
        onnx_outputs = session.run(
            ["logits"],
            {"embeddings": sample_input.cpu().numpy().astype(np.float32)},
        )[0]
        max_abs_diff = float(np.max(np.abs(torch_outputs - onnx_outputs)))
        validation_summary["max_abs_diff"] = max_abs_diff
        validation_summary["validation_provider"] = providers[0]
        validation_summary["allclose"] = bool(
            np.allclose(torch_outputs, onnx_outputs, atol=1e-4)
        )

        if not validation_summary["allclose"]:
            raise RuntimeError(
                f"ONNXRuntime validation failed: max_abs_diff={max_abs_diff}"
            )

    print(json.dumps(validation_summary, indent=2))
    return validation_summary


@hydra.main(version_base=None, config_path="../configs", config_name="export")
def main(config: DictConfig) -> None:
    export_to_onnx(config)


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlflow.pyfunc
import numpy as np
import onnxruntime as ort
import pandas as pd


def normalize_pyfunc_input(model_input: Any) -> np.ndarray:
    if not isinstance(model_input, pd.DataFrame):
        raise TypeError("MLflow model expects a pandas DataFrame as input")

    columns = list(model_input.columns)
    if columns not in (["embedding"], ["inputs"]):
        raise ValueError(
            "MLflow model supports only DataFrame inputs with a single "
            "'embedding' or 'inputs' column"
        )

    features = np.asarray(model_input.iloc[:, 0].tolist(), dtype=np.float32)
    if features.ndim == 1:
        features = features[None, :]
    if features.ndim != 2:
        raise ValueError("Expected a batch of embedding vectors")
    if np.isnan(features).any():
        raise ValueError("Input embeddings contain NaN values")

    return features.astype(np.float32, copy=False)


class ChessCheatDetectorPyfuncModel(mlflow.pyfunc.PythonModel):
    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("session", None)
        return state

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        self.session = ort.InferenceSession(
            context.artifacts["onnx_model"],
            providers=["CPUExecutionProvider"],
        )
        payload = json.loads(Path(context.artifacts["threshold_file"]).read_text())
        self.threshold = float(payload["threshold"])

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        del context, params
        features = normalize_pyfunc_input(model_input)
        logits = self.session.run(
            ["logits"],
            {"embeddings": features},
        )[0]
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        labels = (probabilities >= self.threshold).astype(int)
        return pd.DataFrame(
            {
                "probability": probabilities.reshape(-1).astype(float),
                "label": labels.reshape(-1).astype(int),
            }
        )

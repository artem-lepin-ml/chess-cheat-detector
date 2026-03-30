from __future__ import annotations

import fire

from chess_cheat_detector.infer import run_inference
from chess_cheat_detector.train import main as train_main


class Commands:
    def train(self) -> None:
        train_main()

    def infer(
        self,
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
        print(predictions[:5])


if __name__ == "__main__":
    fire.Fire(Commands)

"""
evaluate.py
-----------
Evaluate a trained model on the HELD-OUT TEST SET and produce the plots.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --model nvidia_bn

This script must be run AFTER scripts/train.py. It loads the saved model,
rebuilds the exact same test split (same seed -> same split), predicts, and
writes metrics + diagnostic plots into artifacts/<model_name>/.

Because the test split is reconstructed from the same seed and never used
during training, the MAE / RMSE / R2 printed here are an honest estimate of
how the model performs on data it has never seen.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import load_config
from src.data import make_splits
from src.dataset import build_dataset
from src.evaluation import (
    compute_metrics,
    plot_pred_vs_actual,
    plot_residuals,
    save_metrics,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a trained steering model.")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--model", default=None,
                   help="model name; defaults to the one in the config")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.model:
        cfg.model.name = args.model

    import numpy as np
    import tensorflow as tf

    out_dir = os.path.join(cfg.paths.artifacts_dir, cfg.model.name)
    model_path = os.path.join(out_dir, "model.keras")
    if not os.path.exists(model_path):
        sys.exit(f"No trained model at {model_path}. Run train.py first.")

    print(f"Loading model: {model_path}")
    model = tf.keras.models.load_model(model_path)

    # same seed -> identical split to the one train.py held out
    splits = make_splits(cfg)
    print(f"Evaluating on the test set ({len(splits.x_test)} samples) ...")

    test_ds = build_dataset(splits.x_test, splits.y_test, cfg, training=False)
    y_pred = model.predict(test_ds, verbose=1).ravel()
    y_true = splits.y_test.ravel()

    metrics = compute_metrics(y_true, y_pred)
    print("\nTest-set results")
    print(f"  MAE  : {metrics['mae']:.4f}")
    print(f"  RMSE : {metrics['rmse']:.4f}")
    print(f"  R2   : {metrics['r2']:.4f}   (1.0 perfect, 0.0 = predicts mean)")

    save_metrics(metrics, os.path.join(out_dir, "test_metrics.json"))
    plot_pred_vs_actual(
        y_true, y_pred, os.path.join(out_dir, "pred_vs_actual.png")
    )
    plot_residuals(y_true, y_pred, os.path.join(out_dir, "residuals.png"))

    print(f"\nAll evaluation artifacts saved to {out_dir}/")


if __name__ == "__main__":
    main()

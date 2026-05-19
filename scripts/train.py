"""
train.py
--------
Train a single steering-prediction model end to end.

Usage:
    python scripts/train.py
    python scripts/train.py --model nvidia_bn        # override the config
    python scripts/train.py --config configs/config.yaml --epochs 20

What it does:
    1. load config + pin random seeds
    2. build train/val/test splits (test is NOT touched here)
    3. build + train the model with EarlyStopping + ModelCheckpoint
    4. save: the trained model, the loss curve, the run summary

Outputs land in   artifacts/<model_name>/

The held-out TEST set is deliberately left for scripts/evaluate.py so the
final reported number is never influenced by training decisions.
"""

from __future__ import annotations

import argparse
import os
import sys

# make `import src.*` work no matter where the script is launched from
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import load_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a steering model.")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--model", default=None,
                   help="override model: nvidia | nvidia_bn | mobilenet")
    p.add_argument("--epochs", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    # command-line overrides take priority over the yaml file
    if args.model:
        cfg.model.name = args.model
    if args.epochs:
        cfg.train.epochs = args.epochs

    import tensorflow as tf  # imported here so --help stays instant

    from src.training import train_one

    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow {tf.__version__} | GPU devices: {len(gpus)}")
    print(f"Training model '{cfg.model.name}' ...")

    out_dir = os.path.join(cfg.paths.artifacts_dir, cfg.model.name)
    summary = train_one(cfg, out_dir, verbose=1)

    print("\nTraining complete.")
    print(f"  best val MAE : {summary['best_val_mae']:.4f}")
    print(f"  time         : {summary['train_seconds'] / 60:.1f} min")
    print(f"  saved to     : {out_dir}/")
    print(f"\nNext: python scripts/evaluate.py --model {cfg.model.name}")


if __name__ == "__main__":
    main()

"""
training.py
-----------
The reusable training routine, factored out so that both `scripts/train.py`
(train one model) and `scripts/benchmark.py` (train and compare all models)
share exactly the same code path. No copy-paste, one source of truth.
"""

from __future__ import annotations

import json
import os
import time

import tensorflow as tf

from src.data import make_splits
from src.dataset import build_dataset
from src.evaluation import plot_loss_curves
from src.models import build_model


def train_one(cfg, out_dir: str, splits=None, verbose: int = 1) -> dict:
    """
    Train a single model end to end and save its artifacts.

    Args:
        cfg     : the loaded config (cfg.model.name selects the architecture).
        out_dir : folder to write model.keras, loss_curve.png, summary into.
        splits  : optional pre-computed DataSplits, so a benchmark run can
                  reuse one identical split across every model (fair compare).
        verbose : Keras verbosity (1 = progress bar, 0 = silent).

    Returns:
        a summary dict (also written to out_dir/train_summary.json).
    """
    os.makedirs(out_dir, exist_ok=True)

    if splits is None:
        splits = make_splits(cfg)

    train_ds = build_dataset(splits.x_train, splits.y_train, cfg, training=True)
    val_ds = build_dataset(splits.x_val, splits.y_val, cfg, training=False)

    model = build_model(cfg)
    if verbose:
        model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=cfg.train.patience,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(out_dir, "model.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=os.path.join(out_dir, "tb_logs")
        ),
    ]

    start = time.time()
    history = model.fit(
        train_ds,
        steps_per_epoch=cfg.train.steps_per_epoch,
        epochs=cfg.train.epochs,
        validation_data=val_ds,
        callbacks=callbacks,
        verbose=verbose,
    )
    elapsed = time.time() - start

    plot_loss_curves(history.history, os.path.join(out_dir, "loss_curve.png"))

    summary = {
        "model": cfg.model.name,
        "epochs_run": len(history.history["loss"]),
        "best_val_loss": float(min(history.history["val_loss"])),
        "best_val_mae": float(min(history.history["val_mae"])),
        "train_seconds": round(elapsed, 1),
        "n_params": int(model.count_params()),
        "splits": {
            "train": len(splits.x_train),
            "val": len(splits.x_val),
            "test": len(splits.x_test),
        },
    }
    with open(os.path.join(out_dir, "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return summary

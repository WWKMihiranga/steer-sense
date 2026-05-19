"""
evaluation.py
-------------
Honest evaluation: metrics + diagnostic plots on the held-out test set.

The original tutorial only plotted training/validation loss curves. That tells
you the model converged, not whether it is any good. Here we report:

  MAE   - mean absolute error, in steering-angle units. Interpretable.
  RMSE  - root mean squared error. Punishes large mistakes more than MAE.
  R2    - coefficient of determination. 1.0 = perfect, 0.0 = no better than
          always predicting the mean. This single number exposes the
          "always predict 0" failure mode the baseline is prone to.

And three plots:
  predicted vs actual scatter   - points should hug the diagonal
  residual histogram            - errors should be centred on 0
  loss curves                   - training sanity check
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")  # no display needed; we only save files
import matplotlib.pyplot as plt
import numpy as np


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return MAE, RMSE and R^2 as a plain dict (easy to dump to JSON)."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {"mae": mae, "rmse": rmse, "r2": r2, "n": int(len(y_true))}


def save_metrics(metrics: dict, path: str) -> None:
    """Write metrics to a JSON file so results are version-controllable."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  metrics -> {path}")


def plot_loss_curves(history: dict, path: str) -> None:
    """Plot training vs validation loss over epochs."""
    plt.figure(figsize=(7, 4))
    plt.plot(history["loss"], label="training")
    plt.plot(history["val_loss"], label="validation")
    plt.xlabel("epoch")
    plt.ylabel("MSE loss")
    plt.title("Training and validation loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  loss curves -> {path}")


def plot_pred_vs_actual(y_true, y_pred, path: str) -> None:
    """Scatter of predicted vs true steering. Perfect = on the diagonal."""
    plt.figure(figsize=(5, 5))
    plt.scatter(y_true, y_pred, s=6, alpha=0.3)
    lim = max(abs(np.min(y_true)), abs(np.max(y_true)), 1.0)
    plt.plot([-lim, lim], [-lim, lim], "r--", linewidth=1)
    plt.xlabel("actual steering")
    plt.ylabel("predicted steering")
    plt.title("Predicted vs actual")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  pred-vs-actual -> {path}")


def plot_residuals(y_true, y_pred, path: str) -> None:
    """Histogram of prediction errors. Should be a tight bell around 0."""
    residuals = np.asarray(y_pred).ravel() - np.asarray(y_true).ravel()
    plt.figure(figsize=(7, 4))
    plt.hist(residuals, bins=50)
    plt.axvline(0, color="r", linestyle="--", linewidth=1)
    plt.xlabel("prediction error (predicted - actual)")
    plt.ylabel("count")
    plt.title("Residual distribution")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  residuals -> {path}")


# --------------------------------------------------------------------------
# Uncertainty plots (Day 4 - Monte Carlo Dropout)
# --------------------------------------------------------------------------
def plot_uncertainty_vs_error(y_true, y_pred, std, path: str) -> dict:
    """
    The key calibration plot: does the model's uncertainty actually track its
    error? For a well-calibrated model, points where it is uncertain (high std)
    should also be points where it is wrong (high |error|).

    Returns the correlation between uncertainty and absolute error so it can be
    reported as a number, not just a picture. A positive correlation means the
    uncertainty estimate is meaningful.
    """
    abs_err = np.abs(np.asarray(y_pred).ravel() - np.asarray(y_true).ravel())
    std = np.asarray(std).ravel()

    corr = float(np.corrcoef(std, abs_err)[0, 1]) if len(std) > 1 else 0.0

    plt.figure(figsize=(6, 5))
    plt.scatter(std, abs_err, s=8, alpha=0.3)
    plt.xlabel("predicted uncertainty (std of MC samples)")
    plt.ylabel("actual absolute error")
    plt.title(f"Uncertainty vs error  (corr = {corr:.3f})")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  uncertainty-vs-error -> {path}")
    return {"uncertainty_error_corr": corr}


def plot_error_by_confidence(y_true, y_pred, std, path: str) -> dict:
    """
    A more practical view: if we sort predictions from most-confident to
    least-confident and bin them, does the error rise as confidence drops?

    This answers "can I trust the model when it says it is confident?". The
    bars should climb left-to-right. Returns the MAE of the most-confident
    half vs the least-confident half.
    """
    abs_err = np.abs(np.asarray(y_pred).ravel() - np.asarray(y_true).ravel())
    std = np.asarray(std).ravel()

    order = np.argsort(std)            # most confident (low std) first
    abs_err_sorted = abs_err[order]

    n_bins = 5
    bin_size = max(1, len(abs_err_sorted) // n_bins)
    bin_means, bin_labels = [], []
    for i in range(n_bins):
        chunk = abs_err_sorted[i * bin_size : (i + 1) * bin_size]
        if len(chunk) == 0:
            continue
        bin_means.append(float(chunk.mean()))
        bin_labels.append(f"{i * 20}-{(i + 1) * 20}%")

    plt.figure(figsize=(7, 4))
    plt.bar(range(len(bin_means)), bin_means)
    plt.xticks(range(len(bin_means)), bin_labels)
    plt.xlabel("confidence percentile (left = most confident)")
    plt.ylabel("mean absolute error")
    plt.title("Error grows as the model gets less confident")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  error-by-confidence -> {path}")

    half = len(abs_err_sorted) // 2
    return {
        "mae_confident_half": float(abs_err_sorted[:half].mean()),
        "mae_uncertain_half": float(abs_err_sorted[half:].mean()),
    }

"""
uncertainty_report.py
---------------------
Day 4 deliverable: run Monte Carlo Dropout on a trained model and produce the
uncertainty analysis.

Usage:
    python scripts/uncertainty_report.py --model nvidia_bn
    python scripts/uncertainty_report.py --model mobilenet --samples 50

Requires a model trained WITH dropout (nvidia_bn or mobilenet). The plain
`nvidia` baseline has no dropout layers, so MC Dropout cannot be applied to it
- the script detects this and exits with a clear message.

What it produces in artifacts/<model>/:
    uncertainty_vs_error.png    is high uncertainty correlated with high error?
    error_by_confidence.png     does error rise as confidence drops?
    most_uncertain.png          the test frames the model was least sure about
    uncertainty_metrics.json    the numbers behind the plots

Why this matters:
    A normal regression model gives a steering angle and nothing else. With MC
    Dropout the model also says how sure it is. If the uncertainty correlates
    with the actual error, the model can be trusted to flag situations it has
    not learned - which is the whole point of "trustworthy" steering.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import load_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Monte Carlo Dropout report.")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--model", default=None,
                   help="model name; must be one trained WITH dropout")
    p.add_argument("--samples", type=int, default=30,
                   help="number of MC forward passes (20-50 typical)")
    return p.parse_args()


def _plot_most_uncertain(splits, means, stds, cfg, path: str, k: int = 6):
    """Show the k test frames with the highest predicted uncertainty."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from src.dataset import _load_image
    from src.preprocess import preprocess

    order = np.argsort(stds)[::-1][:k]  # highest std first

    cols = 3
    rows = (k + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(13, 4 * rows))
    axes = axes.ravel()

    for ax_i, idx in enumerate(order):
        img = preprocess(_load_image(splits.x_test[idx]), cfg)
        axes[ax_i].imshow(img)
        axes[ax_i].set_title(
            f"true={splits.y_test[idx]:.2f}  "
            f"pred={means[idx]:.2f}\n"
            f"uncertainty(std)={stds[idx]:.3f}",
            fontsize=9,
        )
        axes[ax_i].axis("off")
    for ax_i in range(len(order), len(axes)):
        axes[ax_i].axis("off")

    fig.suptitle("Test frames the model was LEAST confident about", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  most-uncertain frames -> {path}")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.model:
        cfg.model.name = args.model

    import tensorflow as tf

    from src.data import make_splits
    from src.dataset import build_dataset
    from src.evaluation import (
        compute_metrics,
        plot_error_by_confidence,
        plot_uncertainty_vs_error,
    )
    from src.uncertainty import mc_predict_dataset, model_supports_mc_dropout

    out_dir = os.path.join(cfg.paths.artifacts_dir, cfg.model.name)
    model_path = os.path.join(out_dir, "model.keras")
    if not os.path.exists(model_path):
        sys.exit(f"No trained model at {model_path}. Train it first.")

    print(f"Loading model: {model_path}")
    model = tf.keras.models.load_model(model_path)

    if not model_supports_mc_dropout(model):
        sys.exit(
            f"Model '{cfg.model.name}' has no Dropout layers, so Monte Carlo "
            f"Dropout does not apply. Use --model nvidia_bn or --model "
            f"mobilenet instead."
        )

    splits = make_splits(cfg)
    test_ds = build_dataset(splits.x_test, splits.y_test, cfg, training=False)

    print(f"Running {args.samples} Monte Carlo forward passes on the test "
          f"set ({len(splits.x_test)} samples) ...")
    means, stds, y_true = mc_predict_dataset(
        model, test_ds, n_samples=args.samples
    )

    # the MC mean is itself a (usually slightly better) point prediction
    point_metrics = compute_metrics(y_true, means)
    print("\nMC-Dropout point prediction (mean of samples)")
    print(f"  MAE  : {point_metrics['mae']:.4f}")
    print(f"  RMSE : {point_metrics['rmse']:.4f}")
    print(f"  R2   : {point_metrics['r2']:.4f}")

    print("\nUncertainty analysis")
    corr = plot_uncertainty_vs_error(
        y_true, means, stds,
        os.path.join(out_dir, "uncertainty_vs_error.png"),
    )
    conf = plot_error_by_confidence(
        y_true, means, stds,
        os.path.join(out_dir, "error_by_confidence.png"),
    )
    _plot_most_uncertain(
        splits, means, stds, cfg,
        os.path.join(out_dir, "most_uncertain.png"),
    )

    metrics = {
        "model": cfg.model.name,
        "mc_samples": args.samples,
        "point_prediction": point_metrics,
        "mean_uncertainty": float(stds.mean()),
        **corr,
        **conf,
    }
    with open(os.path.join(out_dir, "uncertainty_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  uncertainty metrics -> {out_dir}/uncertainty_metrics.json")

    # interpretation, in plain language
    print("\nInterpretation")
    print(f"  uncertainty-vs-error correlation : "
          f"{metrics['uncertainty_error_corr']:.3f}")
    print(f"  MAE on the 50% most-confident    : "
          f"{metrics['mae_confident_half']:.4f}")
    print(f"  MAE on the 50% least-confident   : "
          f"{metrics['mae_uncertain_half']:.4f}")
    if metrics["uncertainty_error_corr"] > 0.1:
        print("  -> uncertainty is meaningful: when the model is unsure, it "
              "is also more likely to be wrong.")
    else:
        print("  -> weak correlation; uncertainty estimate needs more MC "
              "samples or a higher dropout rate.")


if __name__ == "__main__":
    main()

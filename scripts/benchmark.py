"""
benchmark.py
------------
Train ALL THREE architectures on one identical data split and produce a single
comparison table. This is the Day 3 deliverable: evidence that you can design,
run, and fairly compare model architectures.

Usage:
    python scripts/benchmark.py
    python scripts/benchmark.py --epochs 15        # quicker run
    python scripts/benchmark.py --models nvidia nvidia_bn

Why one shared split:
    Every model is trained and tested on the EXACT same train/val/test data.
    If each model made its own split the comparison would be unfair - a model
    might look better only because it got an easier test set.

Outputs:
    artifacts/<model>/          per-model files (model, plots, summaries)
    artifacts/benchmark.json    machine-readable results
    artifacts/benchmark.md      a Markdown table you can paste into the README
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import load_config

DEFAULT_MODELS = ["nvidia", "nvidia_drop", "nvidia_bn", "mobilenet"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark all steering models.")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--epochs", type=int, default=None,
                   help="override epochs for every model")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                   help="subset of models to benchmark")
    return p.parse_args()


def _write_markdown_table(results: list[dict], path: str) -> None:
    """Render the results list as a Markdown table for the README."""
    lines = [
        "# Model Benchmark",
        "",
        "All models trained on one identical data split. Test metrics are on "
        "the held-out test set.",
        "",
        "| Model | Params | Test MAE | Test RMSE | Test R2 | "
        "Epochs | Train time |",
        "|-------|-------:|---------:|----------:|--------:|"
        "-------:|-----------:|",
    ]
    for r in results:
        lines.append(
            f"| {r['model']} "
            f"| {r['n_params']:,} "
            f"| {r['test_mae']:.4f} "
            f"| {r['test_rmse']:.4f} "
            f"| {r['test_r2']:.4f} "
            f"| {r['epochs_run']} "
            f"| {r['train_seconds'] / 60:.1f} min |"
        )
    lines.append("")
    best = min(results, key=lambda r: r["test_mae"])
    lines.append(f"**Best by test MAE: `{best['model']}`** "
                 f"(MAE {best['test_mae']:.4f}, R2 {best['test_r2']:.4f}).")
    lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.epochs:
        cfg.train.epochs = args.epochs

    import tensorflow as tf

    from src.data import make_splits
    from src.dataset import build_dataset
    from src.evaluation import compute_metrics
    from src.training import train_one

    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow {tf.__version__} | GPU devices: {len(gpus)}")

    # ONE split, shared by every model -> fair comparison.
    print("Building the shared data split ...")
    splits = make_splits(cfg)
    print(f"  {splits.summary()}")
    test_ds = build_dataset(splits.x_test, splits.y_test, cfg, training=False)

    results: list[dict] = []
    for name in args.models:
        print("\n" + "=" * 60)
        print(f"  TRAINING: {name}")
        print("=" * 60)

        cfg.model.name = name
        out_dir = os.path.join(cfg.paths.artifacts_dir, name)

        # train (reuses the shared split)
        summary = train_one(cfg, out_dir, splits=splits, verbose=2)

        # evaluate on the shared test set
        model = tf.keras.models.load_model(
            os.path.join(out_dir, "model.keras")
        )
        y_pred = model.predict(test_ds, verbose=0).ravel()
        metrics = compute_metrics(splits.y_test.ravel(), y_pred)

        row = {
            "model": name,
            "n_params": summary["n_params"],
            "epochs_run": summary["epochs_run"],
            "train_seconds": summary["train_seconds"],
            "best_val_mae": summary["best_val_mae"],
            "test_mae": metrics["mae"],
            "test_rmse": metrics["rmse"],
            "test_r2": metrics["r2"],
        }
        results.append(row)
        print(f"  -> {name}: test MAE {metrics['mae']:.4f}, "
              f"R2 {metrics['r2']:.4f}")

    # ---- save the comparison -------------------------------------------
    os.makedirs(cfg.paths.artifacts_dir, exist_ok=True)
    json_path = os.path.join(cfg.paths.artifacts_dir, "benchmark.json")
    md_path = os.path.join(cfg.paths.artifacts_dir, "benchmark.md")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    _write_markdown_table(results, md_path)

    print("\n" + "=" * 60)
    print("  BENCHMARK COMPLETE")
    print("=" * 60)
    for r in results:
        print(f"  {r['model']:12s}  MAE {r['test_mae']:.4f}  "
              f"RMSE {r['test_rmse']:.4f}  R2 {r['test_r2']:.4f}")
    best = min(results, key=lambda r: r["test_mae"])
    print(f"\n  Best by test MAE: {best['model']}")
    print(f"  Results table   : {md_path}")
    print(f"\nNext: python scripts/uncertainty_report.py --model {best['model']}")


if __name__ == "__main__":
    main()

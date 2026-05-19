"""
optimize.py
-----------
Day 5 deliverable: convert the trained Keras model to TensorFlow Lite, with and
without quantization, and benchmark the trade-offs.

Usage:
    python scripts/optimize.py --model nvidia_drop

Why this matters
----------------
A self-driving model has to run in real time on a car's onboard computer, not
a datacentre GPU. Two things decide whether it can: the model's SIZE (does it
fit in limited memory) and its LATENCY (can it predict fast enough between
camera frames). TensorFlow Lite is the standard tool for shrinking and speeding
up a model for edge devices.

What it does
------------
1. Converts the .keras model to a plain TFLite model (float32).
2. Converts it again with DYNAMIC-RANGE QUANTIZATION - weights stored as 8-bit
   integers instead of 32-bit floats. This is ~4x smaller with usually only a
   tiny accuracy change.
3. Measures, for the original Keras model and both TFLite models:
       - file size on disk
       - average inference latency per image
       - test-set MAE (so we can see if quantization hurt accuracy)
4. Writes a comparison table.

Outputs in artifacts/<model>/:
    model_fp32.tflite          converted, not quantized
    model_int8.tflite          weight-quantized (the deployable artifact)
    optimization_report.md     the size / latency / accuracy table
    optimization.json          the same numbers, machine-readable
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import load_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TFLite optimization benchmark.")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--model", default=None, help="trained model name")
    p.add_argument("--latency-runs", type=int, default=200,
                   help="number of images to time for the latency average")
    return p.parse_args()


def _size_kb(path: str) -> float:
    return os.path.getsize(path) / 1024.0


def _tflite_mae_and_latency(tflite_path, images, y_true, n_latency):
    """Run a TFLite model over the test images; return (mae, ms_per_image)."""
    import numpy as np
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    in_detail = interpreter.get_input_details()[0]
    out_detail = interpreter.get_output_details()[0]

    # Dynamic-range quantization keeps float32 inputs/outputs (only the
    # weights are int8), so we cast to whatever dtype the interpreter wants.
    in_dtype = in_detail["dtype"]

    preds = []
    for img in images:
        x = img[np.newaxis, ...].astype(in_dtype)
        interpreter.set_tensor(in_detail["index"], x)
        interpreter.invoke()
        preds.append(float(interpreter.get_tensor(out_detail["index"])[0, 0]))
    preds = np.asarray(preds)
    mae = float(np.mean(np.abs(preds - y_true)))

    # time a subset of images for the latency figure
    sample = images[:n_latency]
    start = time.time()
    for img in sample:
        x = img[np.newaxis, ...].astype(in_dtype)
        interpreter.set_tensor(in_detail["index"], x)
        interpreter.invoke()
        interpreter.get_tensor(out_detail["index"])
    ms = (time.time() - start) / len(sample) * 1000.0
    return mae, ms


def _make_converter(model, saved_dir, tf):
    """
    Return a fresh TFLiteConverter, trying conversion paths in order of
    reliability across TensorFlow versions.

    1. from_saved_model      - the officially recommended path.
    2. from_concrete_functions - a stable fallback that wraps the model in a
                                 tf.function with an explicit input signature.

    Different TF 2.x / Python combinations break in different ways; trying
    both means the script works without the user pinning an exact TF build.
    """
    try:
        return tf.lite.TFLiteConverter.from_saved_model(saved_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"  (from_saved_model unavailable: {exc}; using concrete fn)")
        in_shape = [1] + list(model.input_shape[1:])

        @tf.function(input_signature=[tf.TensorSpec(in_shape, tf.float32)])
        def _serve(x):
            return model(x)

        concrete = _serve.get_concrete_function()
        return tf.lite.TFLiteConverter.from_concrete_functions(
            [concrete], model
        )


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.model:
        cfg.model.name = args.model

    import numpy as np
    import tensorflow as tf

    from src.data import make_splits
    from src.dataset import _load_image
    from src.preprocess import preprocess

    out_dir = os.path.join(cfg.paths.artifacts_dir, cfg.model.name)
    keras_path = os.path.join(out_dir, "model.keras")
    if not os.path.exists(keras_path):
        sys.exit(f"No trained model at {keras_path}. Train it first.")

    print(f"Loading model: {keras_path}")
    model = tf.keras.models.load_model(keras_path)

    # load the test images into memory once (small dataset, fine for 16 GB)
    print("Loading test images ...")
    splits = make_splits(cfg)
    images = np.stack(
        [preprocess(_load_image(p), cfg) for p in splits.x_test]
    ).astype(np.float32)
    y_true = splits.y_test.ravel()

    # ---- baseline: the Keras model ------------------------------------
    print("Benchmarking the original Keras model ...")
    keras_pred = model.predict(images, batch_size=64, verbose=0).ravel()
    keras_mae = float(np.mean(np.abs(keras_pred - y_true)))

    sample = images[: args.latency_runs]
    start = time.time()
    for img in sample:
        model(img[np.newaxis, ...], training=False)
    keras_ms = (time.time() - start) / len(sample) * 1000.0

    # ---- export once to SavedModel ------------------------------------
    # The SavedModel format is the most reliable conversion source. Exporting
    # may fail on some TF builds; the converter helper falls back if so.
    saved_dir = os.path.join(out_dir, "_saved_model")
    try:
        print("Exporting to SavedModel (intermediate format) ...")
        model.export(saved_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"  (SavedModel export skipped: {exc})")
        saved_dir = None

    # ---- conversion 1: plain float32 TFLite ---------------------------
    print("Converting to TFLite (float32) ...")
    fp32_model = _make_converter(model, saved_dir, tf).convert()
    fp32_path = os.path.join(out_dir, "model_fp32.tflite")
    with open(fp32_path, "wb") as f:
        f.write(fp32_model)

    # ---- conversion 2: dynamic-range (int8 weight) quantization -------
    print("Converting to TFLite (int8 weight-quantized) ...")
    converter = _make_converter(model, saved_dir, tf)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    int8_model = converter.convert()
    int8_path = os.path.join(out_dir, "model_int8.tflite")
    with open(int8_path, "wb") as f:
        f.write(int8_model)

    # ---- benchmark both TFLite models ---------------------------------
    print("Benchmarking the TFLite models ...")
    fp32_mae, fp32_ms = _tflite_mae_and_latency(
        fp32_path, images, y_true, args.latency_runs
    )
    int8_mae, int8_ms = _tflite_mae_and_latency(
        int8_path, images, y_true, args.latency_runs
    )

    # ---- assemble the report ------------------------------------------
    rows = [
        {
            "variant": "Keras (.keras) float32",
            "size_kb": round(_size_kb(keras_path), 1),
            "latency_ms": round(keras_ms, 3),
            "test_mae": round(keras_mae, 4),
        },
        {
            "variant": "TFLite float32",
            "size_kb": round(_size_kb(fp32_path), 1),
            "latency_ms": round(fp32_ms, 3),
            "test_mae": round(fp32_mae, 4),
        },
        {
            "variant": "TFLite int8 (quantized)",
            "size_kb": round(_size_kb(int8_path), 1),
            "latency_ms": round(int8_ms, 3),
            "test_mae": round(int8_mae, 4),
        },
    ]

    with open(os.path.join(out_dir, "optimization.json"), "w") as f:
        json.dump(rows, f, indent=2)

    lines = [
        f"# Optimization Report - {cfg.model.name}",
        "",
        "Model converted to TensorFlow Lite for edge deployment. "
        "Quantization stores weights as 8-bit integers instead of 32-bit "
        "floats.",
        "",
        "| Variant | Size (KB) | Latency (ms/image) | Test MAE |",
        "|---------|----------:|-------------------:|---------:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['variant']} | {r['size_kb']:.1f} "
            f"| {r['latency_ms']:.3f} | {r['test_mae']:.4f} |"
        )
    shrink = _size_kb(keras_path) / max(_size_kb(int8_path), 0.001)
    lines += [
        "",
        f"Quantization shrank the model about **{shrink:.1f}x** "
        f"(from {_size_kb(keras_path):.0f} KB to "
        f"{_size_kb(int8_path):.0f} KB).",
        f"Accuracy change from quantization: "
        f"MAE {keras_mae:.4f} -> {int8_mae:.4f} "
        f"(delta {int8_mae - keras_mae:+.4f}).",
        "",
    ]
    md_path = os.path.join(out_dir, "optimization_report.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines))

    # ---- console summary ----------------------------------------------
    print("\n" + "=" * 60)
    print("  OPTIMIZATION COMPLETE")
    print("=" * 60)
    for r in rows:
        print(f"  {r['variant']:26s}  {r['size_kb']:8.1f} KB  "
              f"{r['latency_ms']:7.3f} ms  MAE {r['test_mae']:.4f}")
    print(f"\n  Quantization shrank the model ~{shrink:.1f}x "
          f"with MAE change {int8_mae - keras_mae:+.4f}")
    print(f"  Report -> {md_path}")


if __name__ == "__main__":
    main()

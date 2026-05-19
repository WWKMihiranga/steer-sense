"""
gradcam_report.py
-----------------
Day 5 deliverable: generate Grad-CAM saliency visualisations for a trained
model, so you can see what the network looks at when it steers.

Usage:
    python scripts/gradcam_report.py --model nvidia_drop
    python scripts/gradcam_report.py --model nvidia_drop --num 8

Produces, in artifacts/<model>/:
    gradcam_gallery.png   a grid of test frames, each shown next to its
                          Grad-CAM heatmap overlay, with the true and
                          predicted steering angle.

Reading the result:
    Warm colours (red/yellow) mark the regions that most influenced the
    steering prediction. For a well-behaved model these sit on the road
    surface and the lane edges - not on the sky or the trees. If the model
    were "cheating" (keying off irrelevant background), this is where it
    would show.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import load_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Grad-CAM saliency report.")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--model", default=None, help="trained model name")
    p.add_argument("--num", type=int, default=6,
                   help="how many test frames to visualise")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.model:
        cfg.model.name = args.model

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import tensorflow as tf

    from src.data import make_splits
    from src.dataset import _load_image
    from src.explain import compute_gradcam, overlay_heatmap
    from src.preprocess import preprocess

    out_dir = os.path.join(cfg.paths.artifacts_dir, cfg.model.name)
    model_path = os.path.join(out_dir, "model.keras")
    if not os.path.exists(model_path):
        sys.exit(f"No trained model at {model_path}. Train it first.")

    print(f"Loading model: {model_path}")
    model = tf.keras.models.load_model(model_path)

    splits = make_splits(cfg)

    # Pick a spread of frames: some straight, some turning, so the gallery
    # shows the model on varied inputs rather than six near-identical frames.
    order = np.argsort(np.abs(splits.y_test))
    n = min(args.num, len(order))
    picks = np.linspace(0, len(order) - 1, n).astype(int)
    indices = order[picks]

    print(f"Generating Grad-CAM for {n} test frames ...")
    fig, axes = plt.subplots(n, 2, figsize=(11, 3 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for row, idx in enumerate(indices):
        img = preprocess(_load_image(splits.x_test[idx]), cfg)
        pred = float(model.predict(img[np.newaxis, ...], verbose=0)[0, 0])
        true = float(splits.y_test[idx])

        heatmap = compute_gradcam(model, img)
        overlay = overlay_heatmap(img, heatmap)

        axes[row, 0].imshow(np.clip(img, 0, 1))
        axes[row, 0].set_title(
            f"input  |  true={true:.2f}  pred={pred:.2f}", fontsize=9
        )
        axes[row, 0].axis("off")

        axes[row, 1].imshow(overlay)
        axes[row, 1].set_title("Grad-CAM (where the model looks)", fontsize=9)
        axes[row, 1].axis("off")

    fig.suptitle(
        f"Grad-CAM saliency - {cfg.model.name}\n"
        f"warm regions drove the steering decision",
        y=1.01,
    )
    fig.tight_layout()
    gallery_path = os.path.join(out_dir, "gradcam_gallery.png")
    fig.savefig(gallery_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"  gallery -> {gallery_path}")
    print("\nDone. Open the gallery and check the warm regions sit on the "
          "road and lane edges, not the sky.")


if __name__ == "__main__":
    main()

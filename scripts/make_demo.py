"""
make_demo.py
------------
Render a demo video of the trained model "driving" the recorded footage.

This is an OFFLINE (open-loop) demo: the model is shown the real frames a human
drove and predicts a steering angle for each. It does NOT close the loop (the
model's steering does not change where the car goes next) - that would need a
live simulator. An open-loop replay is a standard, honest way to demo a
behavioral-cloning model, and it is the right fit for this project because it
can also visualise the model's Monte Carlo Dropout uncertainty.

What the video shows, per frame:
    - the actual road camera image
    - a steering-wheel graphic rotated to the model's PREDICTED angle
    - the human's TRUE angle drawn alongside, to show how closely they track
    - the MC-Dropout uncertainty as a shaded arc around the wheel
    - a running mean-absolute-error counter

Usage:
    python scripts/make_demo.py --model nvidia_drop --gif              # short
    python scripts/make_demo.py --model nvidia_drop --gif --full       # full run
    python scripts/make_demo.py --model nvidia_drop --seconds 15 --gif

Outputs in artifacts/<model>/:
    demo_short.mp4 / demo_short.gif   a short clip (default ~20 s)
    demo_full.mp4  / demo_full.gif    the entire recorded run (with --full)
The short and full versions use different filenames, so running both keeps
both. The short GIF is the one to embed in a README; the full MP4 is the one
to play in an interview.

Dependencies: only OpenCV + NumPy (+ imageio for the GIF), all already
required by the project. No simulator, no extra installs.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np

from src.config import load_config

# canvas layout (pixels)
PANEL_W = 960
PANEL_H = 480
ROAD_W = 600          # the road image occupies the left part
WHEEL_BOX = 360       # the right part holds the steering wheel + readouts


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render a driving demo video.")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--model", default=None, help="trained model name")
    p.add_argument("--seconds", type=float, default=20.0,
                   help="length of the clip in seconds (ignored with --full)")
    p.add_argument("--fps", type=int, default=30, help="frames per second")
    p.add_argument("--full", action="store_true",
                   help="render the entire recorded run, not a short clip")
    p.add_argument("--gif", action="store_true",
                   help="also write a looping demo.gif for the README")
    p.add_argument("--mc-samples", type=int, default=20,
                   help="Monte Carlo Dropout passes per frame (0 = disable)")
    return p.parse_args()


def _draw_wheel(canvas, cx, cy, radius, angle, color, thickness=3):
    """
    Draw a steering wheel rotated by `angle` (a steering value in [-1, 1]).

    A steering value of 1.0 is mapped to a 90-degree wheel turn, which is just
    a visual convention so the rotation is clearly visible.
    """
    rot_deg = angle * 90.0
    cv2.circle(canvas, (cx, cy), radius, color, thickness)
    cv2.circle(canvas, (cx, cy), 6, color, -1)

    # three spokes, rotated with the wheel
    for base in (0.0, 120.0, 240.0):
        theta = np.radians(base + rot_deg - 90.0)
        x = int(cx + radius * np.cos(theta))
        y = int(cy + radius * np.sin(theta))
        cv2.line(canvas, (cx, cy), (x, y), color, thickness)


def _draw_uncertainty_arc(canvas, cx, cy, radius, angle, std):
    """
    Draw a shaded arc spanning angle +/- std, i.e. the model's confidence
    interval around its predicted steering. A wide arc = the model is unsure.
    """
    if std <= 0:
        return
    centre_deg = angle * 90.0 - 90.0
    spread_deg = min(std * 90.0, 80.0)  # cap so it stays on screen
    cv2.ellipse(
        canvas, (cx, cy), (radius + 14, radius + 14),
        0.0, centre_deg - spread_deg, centre_deg + spread_deg,
        (0, 180, 255), 6,
    )


def _compose_frame(road_rgb, true_angle, pred_angle, std, running_mae):
    """Build one full demo frame (returned as a BGR image for OpenCV video)."""
    canvas = np.full((PANEL_H, PANEL_W, 3), 22, dtype=np.uint8)

    # --- left: the road image -----------------------------------------
    road = cv2.resize(road_rgb, (ROAD_W, PANEL_H))
    canvas[:, :ROAD_W] = cv2.cvtColor(road, cv2.COLOR_RGB2BGR)

    # --- right panel: wheels + readouts -------------------------------
    px = ROAD_W + (PANEL_W - ROAD_W) // 2
    wheel_cy = 130
    radius = 78

    # predicted wheel (green) with its uncertainty arc - the main element
    if std is not None:
        _draw_uncertainty_arc(canvas, px, wheel_cy, radius, pred_angle, std)
    _draw_wheel(canvas, px, wheel_cy, radius, pred_angle, (90, 230, 90), 3)
    cv2.putText(canvas, "MODEL", (px - 28, wheel_cy + radius + 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 230, 90), 1, cv2.LINE_AA)

    # smaller reference wheel for the true human angle (grey), set apart
    ref_cx = ROAD_W + 70
    ref_cy = 270
    _draw_wheel(canvas, ref_cx, ref_cy, 34, true_angle, (150, 150, 150), 2)
    cv2.putText(canvas, "HUMAN", (ref_cx - 26, ref_cy + 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1,
                cv2.LINE_AA)

    # --- text readouts -------------------------------------------------
    def _text(s, y, color=(235, 235, 235), scale=0.6):
        cv2.putText(canvas, s, (ROAD_W + 150, y),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    cv2.putText(canvas, "MODEL STEERING DEMO", (ROAD_W + 20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 230, 90), 1, cv2.LINE_AA)
    _text(f"predicted : {pred_angle:+.3f}", 250, (90, 230, 90), 0.55)
    _text(f"human     : {true_angle:+.3f}", 277, (170, 170, 170), 0.55)
    if std is not None:
        _text(f"uncertainty: {std:.3f}", 304, (0, 180, 255), 0.55)
    _text(f"running MAE: {running_mae:.3f}", 331, (235, 235, 235), 0.55)
    cv2.putText(canvas, "open-loop replay (not a live sim)",
                (ROAD_W + 20, 458),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 110, 110), 1,
                cv2.LINE_AA)

    return canvas


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.model:
        cfg.model.name = args.model

    import tensorflow as tf

    from src.data import load_driving_log
    from src.dataset import _load_image
    from src.preprocess import preprocess
    from src.uncertainty import mc_predict, model_supports_mc_dropout

    out_dir = os.path.join(cfg.paths.artifacts_dir, cfg.model.name)
    model_path = os.path.join(out_dir, "model.keras")
    if not os.path.exists(model_path):
        sys.exit(f"No trained model at {model_path}. Train it first.")

    print(f"Loading model: {model_path}")
    model = tf.keras.models.load_model(model_path)

    use_mc = args.mc_samples > 0 and model_supports_mc_dropout(model)
    if args.mc_samples > 0 and not use_mc:
        print("  (model has no dropout layers - uncertainty arc disabled)")

    # load the recorded run in time order (the CSV is chronological)
    df = load_driving_log(cfg.data.data_dir, cfg.data.log_name)
    img_dir = os.path.join(cfg.data.data_dir, cfg.data.img_subdir)

    total = len(df)
    if not args.full:
        n_frames = min(total, int(args.seconds * args.fps))
        # take a slice from the middle - more interesting than the start
        start = max(0, (total - n_frames) // 2)
        df = df.iloc[start : start + n_frames].reset_index(drop=True)
    print(f"Rendering {len(df)} frames at {args.fps} fps "
          f"({'full run' if args.full else f'~{args.seconds:.0f}s clip'}) ...")

    # name outputs by version so a short clip and a full run can coexist
    tag = "full" if args.full else "short"
    mp4_path = os.path.join(out_dir, f"demo_{tag}.mp4")
    writer = cv2.VideoWriter(
        mp4_path, cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps, (PANEL_W, PANEL_H),
    )

    gif_frames = []
    abs_errors = []

    for i, row in enumerate(df.itertuples(index=False)):
        center_path = os.path.join(img_dir, row.center)
        road_rgb = _load_image(center_path)
        model_in = preprocess(road_rgb, cfg)

        if use_mc:
            mean, std = mc_predict(
                model, model_in[np.newaxis, ...], n_samples=args.mc_samples
            )
            pred, unc = float(mean[0]), float(std[0])
        else:
            pred = float(model.predict(model_in[np.newaxis, ...], verbose=0)[0, 0])
            unc = None

        true_angle = float(row.steering)
        abs_errors.append(abs(pred - true_angle))
        running_mae = float(np.mean(abs_errors))

        frame = _compose_frame(road_rgb, true_angle, pred, unc, running_mae)
        writer.write(frame)

        # collect a downsampled set of frames for the GIF (short clip only)
        if args.gif and not args.full and i % 3 == 0:
            small = cv2.resize(frame, (PANEL_W // 2, PANEL_H // 2))
            gif_frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))

        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(df)} frames  (running MAE {running_mae:.3f})")

    writer.release()
    print(f"\n  video -> {mp4_path}")
    print(f"  final running MAE over the clip: {np.mean(abs_errors):.4f}")

    # ---- optional GIF --------------------------------------------------
    # A GIF of the entire run would be very large (tens of MB) and unsuitable
    # for a README, so GIFs are produced for the short clip only. The full
    # run still gets its MP4, which stays a sensible size at any length.
    if args.gif and args.full:
        print("  (GIF skipped for --full: a full-run GIF is too large for a "
              "README; use demo_full.mp4, or the short GIF)")
    elif args.gif:
        gif_path = os.path.join(out_dir, f"demo_{tag}.gif")
        try:
            import imageio.v2 as imageio

            imageio.mimsave(gif_path, gif_frames, fps=args.fps // 3, loop=0)
            print(f"  gif   -> {gif_path}")
        except ImportError:
            print("  (GIF skipped: `pip install imageio` to enable it)")

    made_gif = args.gif and not args.full
    if made_gif:
        print(f"\nDone. Wrote demo_{tag}.mp4 and demo_{tag}.gif.")
    else:
        print(f"\nDone. Wrote demo_{tag}.mp4.")


if __name__ == "__main__":
    main()

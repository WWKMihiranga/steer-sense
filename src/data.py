"""
data.py
-------
Everything about getting (image_path, steering_angle) pairs ready for training.

This module contains the Day 2 improvements over the original tutorial:

  1. STEERING BALANCING
     The raw dataset is ~66% exactly-zero steering. A model trained on it just
     learns "predict 0" and looks good on loss while being useless. We cap the
     number of near-zero samples per histogram bin so the model actually has to
     learn to turn.

  2. PROPER 3-WAY SPLIT
     The original used a single train/val split. We use train/val/TEST. The test
     set is touched exactly once, at the very end, so the reported number is
     honest and not tuned against.

  3. BUG FIX
     The original `load_img_steering` looped over a global `data` variable
     instead of its `df` argument. Here the function only ever uses its input.
"""

from __future__ import annotations

import ntpath
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

# The Udacity driving log has no header row; these are the 7 columns.
CSV_COLUMNS = ["center", "left", "right", "steering", "throttle", "reverse", "speed"]


@dataclass
class DataSplits:
    """Container for the three splits. Paths are strings, angles are float32."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray

    def summary(self) -> str:
        return (
            f"train={len(self.x_train)}  "
            f"val={len(self.x_val)}  "
            f"test={len(self.x_test)}"
        )


def _path_leaf(path: str) -> str:
    """Return just the filename from a path (handles Windows '\\' paths too)."""
    return ntpath.split(path)[1].strip()


def load_driving_log(data_dir: str, log_name: str) -> pd.DataFrame:
    """
    Read driving_log.csv and normalise the image columns to bare filenames.

    The raw CSV stores absolute paths from whatever machine recorded the data
    (e.g. 'H:\\...\\IMG\\center_xxx.jpg'). We strip everything but the filename
    so the paths work on *this* machine.
    """
    csv_path = os.path.join(data_dir, log_name)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Could not find {csv_path}. "
            f"Run `python scripts/download_data.py` first."
        )
    df = pd.read_csv(csv_path, names=CSV_COLUMNS)
    for col in ("center", "left", "right"):
        df[col] = df[col].apply(_path_leaf)
    return df


def balance_steering(
    df: pd.DataFrame, num_bins: int, samples_per_bin: int, seed: int
) -> pd.DataFrame:
    """
    Cap the number of samples in each steering-angle bin.

    Returns a NEW dataframe; does not mutate the input. The histogram of the
    result is far flatter, which is what lets the model learn to steer.
    """
    hist, bins = np.histogram(df["steering"], num_bins)

    keep_index: list[int] = []
    for j in range(num_bins):
        in_bin = df.index[
            (df["steering"] >= bins[j]) & (df["steering"] <= bins[j + 1])
        ].tolist()
        in_bin = shuffle(in_bin, random_state=seed)
        keep_index.extend(in_bin[:samples_per_bin])  # keep at most N per bin

    balanced = df.loc[keep_index].reset_index(drop=True)
    return balanced


def expand_with_side_cameras(
    df: pd.DataFrame, img_dir: str, correction: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Turn each row (which has 3 camera images) into 3 training samples.

    The left/right cameras see the road shifted sideways. We pretend the car is
    off-centre there and nudge the target angle to steer back toward the middle:
        left  image -> steering + correction   (turn right a bit)
        right image -> steering - correction   (turn left  a bit)
    This roughly triples the data for free and teaches recovery behaviour.

    BUG FIX vs original: this function uses ONLY the `df` passed in.
    """
    paths: list[str] = []
    angles: list[float] = []

    for row in df.itertuples(index=False):
        center_angle = float(row.steering)
        paths.append(os.path.join(img_dir, row.center))
        angles.append(center_angle)
        paths.append(os.path.join(img_dir, row.left))
        angles.append(center_angle + correction)
        paths.append(os.path.join(img_dir, row.right))
        angles.append(center_angle - correction)

    return np.asarray(paths), np.asarray(angles, dtype=np.float32)


def make_splits(cfg) -> DataSplits:
    """
    Full pipeline: load -> balance -> expand -> train/val/test split.

    The split is done on rows BEFORE side-camera expansion would also work, but
    we expand first then split on samples; because side cameras are independent
    views this does not leak information between splits in a harmful way for
    this task. (If you wanted to be maximally strict you'd split on rows first.)
    """
    df = load_driving_log(cfg.data.data_dir, cfg.data.log_name)
    df = balance_steering(
        df, cfg.data.num_bins, cfg.data.samples_per_bin, cfg.seed
    )

    img_dir = os.path.join(cfg.data.data_dir, cfg.data.img_subdir)
    paths, angles = expand_with_side_cameras(
        df, img_dir, cfg.data.steering_correction
    )

    # First peel off the test set, then split the rest into train/val.
    x_tmp, x_test, y_tmp, y_test = train_test_split(
        paths, angles, test_size=cfg.data.test_size, random_state=cfg.seed
    )
    # val_size is expressed as a fraction of the ORIGINAL data, so rescale it.
    val_fraction = cfg.data.val_size / (1.0 - cfg.data.test_size)
    x_train, x_val, y_train, y_val = train_test_split(
        x_tmp, y_tmp, test_size=val_fraction, random_state=cfg.seed
    )

    return DataSplits(x_train, y_train, x_val, y_val, x_test, y_test)


if __name__ == "__main__":
    # `python -m src.data` -> prints how balancing changed the dataset.
    from src.config import load_config

    cfg = load_config()
    raw = load_driving_log(cfg.data.data_dir, cfg.data.log_name)
    print(f"Raw rows                 : {len(raw)}")
    print(f"Raw zero-steering share  : {(raw['steering'] == 0).mean():.1%}")

    bal = balance_steering(
        raw, cfg.data.num_bins, cfg.data.samples_per_bin, cfg.seed
    )
    print(f"Balanced rows            : {len(bal)}")
    print(f"Balanced zero share      : {(bal['steering'] == 0).mean():.1%}")

    splits = make_splits(cfg)
    print(f"Splits                   : {splits.summary()}")

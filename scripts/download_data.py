"""
download_data.py
----------------
Fetch the free, public driving dataset used to train the model.

The dataset is the well-known Udacity-style track recording hosted at
https://github.com/rslim087a/track  (this is the exact dataset the original
tutorial used). It contains driving_log.csv plus an IMG/ folder of camera
frames. It is free and requires no account.

Usage:
    python scripts/download_data.py

After it finishes you will have:
    track/
        driving_log.csv
        IMG/
            center_*.jpg
            left_*.jpg
            right_*.jpg
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/rslim087a/track"
TARGET = Path("track")


def main() -> None:
    if TARGET.exists() and (TARGET / "driving_log.csv").exists():
        print(f"'{TARGET}' already exists - nothing to download.")
        return

    if shutil.which("git") is None:
        sys.exit(
            "ERROR: git is not installed. Install git, or download the "
            f"dataset manually from {REPO_URL} and unzip it to ./track"
        )

    print(f"Cloning dataset from {REPO_URL} ...")
    print("(this is ~1-2 GB of images and may take a few minutes)")
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", REPO_URL, str(TARGET)],
            check=True,
        )
    except subprocess.CalledProcessError:
        sys.exit(
            "ERROR: git clone failed. Check your internet connection, or "
            f"download the repo ZIP manually from {REPO_URL}"
        )

    log = TARGET / "driving_log.csv"
    img = TARGET / "IMG"
    if not log.exists() or not img.exists():
        sys.exit(
            "ERROR: the clone finished but driving_log.csv or IMG/ is "
            "missing. The upstream repo layout may have changed."
        )

    n_images = sum(1 for _ in img.glob("*.jpg"))
    print("Done.")
    print(f"  {log}  ({log.stat().st_size // 1024} KB)")
    print(f"  {img}  ({n_images} images)")


if __name__ == "__main__":
    main()

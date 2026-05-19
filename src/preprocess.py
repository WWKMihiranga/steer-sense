"""
preprocess.py
-------------
Image preprocessing and data augmentation.

Preprocessing (always applied, train + val + test + inference):
  crop -> RGB->YUV -> blur -> resize -> scale to [0, 1]
This must be IDENTICAL everywhere, or the model sees different inputs at test
time than it trained on. That is why it lives in one function.

Augmentation (training only):
  random pan / zoom / brightness / horizontal-flip
Augmentation is done with plain OpenCV + NumPy instead of the `imgaug` library
the original used. Reason: `imgaug` is old and unmaintained and pins ancient
NumPy versions, which breaks installs on a modern M-series Mac. Pure OpenCV is
faster, has no extra dependency, and gives us full control.
"""

from __future__ import annotations

import cv2
import numpy as np


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
def preprocess(img: np.ndarray, cfg) -> np.ndarray:
    """
    Convert a raw RGB camera frame into the model's input tensor.

    Steps and why:
      crop      : remove sky/trees (top) and car hood (bottom) - noise the
                  steering decision should not depend on.
      RGB->YUV  : the NVIDIA paper uses YUV; the Y channel isolates brightness
                  which helps the network generalise across lighting.
      blur      : a light 3x3 Gaussian removes high-frequency JPEG noise.
      resize    : 200x66 is the fixed NVIDIA input size.
      /255      : scale pixels to [0, 1] so gradients behave well.
    """
    img = img[cfg.image.crop_top : cfg.image.crop_bottom, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (cfg.image.width, cfg.image.height))
    img = img.astype(np.float32) / 255.0
    return img


# --------------------------------------------------------------------------
# Augmentation primitives (training only)
# --------------------------------------------------------------------------
def _random_pan(img: np.ndarray, max_frac: float = 0.10) -> np.ndarray:
    """Shift the image a little horizontally + vertically."""
    h, w = img.shape[:2]
    tx = np.random.uniform(-max_frac, max_frac) * w
    ty = np.random.uniform(-max_frac, max_frac) * h
    mat = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(img, mat, (w, h))


def _random_zoom(img: np.ndarray, max_scale: float = 1.30) -> np.ndarray:
    """Zoom in by a random factor between 1.0x and max_scale."""
    h, w = img.shape[:2]
    scale = np.random.uniform(1.0, max_scale)
    resized = cv2.resize(img, None, fx=scale, fy=scale)
    # centre-crop back to the original size
    y0 = (resized.shape[0] - h) // 2
    x0 = (resized.shape[1] - w) // 2
    return resized[y0 : y0 + h, x0 : x0 + w]


def _random_brightness(img: np.ndarray) -> np.ndarray:
    """Multiply brightness by a random factor to simulate lighting changes."""
    factor = np.random.uniform(0.2, 1.2)
    out = img.astype(np.float32) * factor
    return np.clip(out, 0, 255).astype(np.uint8)


def _random_flip(img: np.ndarray, steering: float) -> tuple[np.ndarray, float]:
    """
    Mirror the image left<->right. The steering sign MUST flip with it,
    otherwise the label is wrong. This is the single most effective
    augmentation because it perfectly balances left vs right turns.
    """
    return cv2.flip(img, 1), -steering


def augment(img: np.ndarray, steering: float) -> tuple[np.ndarray, float]:
    """
    Apply each augmentation with 50% probability. Returns a uint8 RGB image
    (NOT yet preprocessed) and the possibly-flipped steering angle.
    """
    if np.random.rand() < 0.5:
        img = _random_pan(img)
    if np.random.rand() < 0.5:
        img = _random_zoom(img)
    if np.random.rand() < 0.5:
        img = _random_brightness(img)
    if np.random.rand() < 0.5:
        img, steering = _random_flip(img, steering)
    return img, steering

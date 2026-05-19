"""
dataset.py
----------
Builds efficient `tf.data` pipelines from the (path, angle) arrays.

Why tf.data instead of the original Python generator + `fit_generator`:
  - `fit_generator` was removed from modern TensorFlow; `model.fit` accepts a
    tf.data.Dataset directly.
  - tf.data prefetches and loads images on background threads, so the M4 GPU
    is not left idle waiting for the CPU to decode JPEGs.
  - it is the standard, expected way to feed data in current TensorFlow.

The training pipeline augments on the fly; val/test pipelines do not.
"""

from __future__ import annotations

import cv2
import numpy as np
import tensorflow as tf

from src.preprocess import augment, preprocess


def _load_image(path: str) -> np.ndarray:
    """Read a JPEG from disk as an RGB uint8 array."""
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(f"Image not found or unreadable: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _make_py_mapper(cfg, training: bool):
    """
    Create the function tf.data calls for each (path, angle) pair.

    It runs in pure Python (wrapped by tf.py_function) because OpenCV image ops
    are simplest that way. For 66x200 images this is plenty fast.
    """

    def _process(path_tensor, angle_tensor):
        path = path_tensor.numpy().decode("utf-8")
        angle = float(angle_tensor.numpy())

        img = _load_image(path)
        if training:
            img, angle = augment(img, angle)  # train-only augmentation
        img = preprocess(img, cfg)            # always-applied preprocessing

        return img.astype(np.float32), np.float32(angle)

    return _process


def build_dataset(
    paths: np.ndarray,
    angles: np.ndarray,
    cfg,
    training: bool,
) -> tf.data.Dataset:
    """
    Turn parallel arrays of image paths and steering angles into a batched,
    prefetched tf.data.Dataset ready for `model.fit` / `model.evaluate`.
    """
    process = _make_py_mapper(cfg, training)

    out_shape = (cfg.image.height, cfg.image.width, cfg.image.channels)

    def _tf_wrapper(path, angle):
        img, ang = tf.py_function(process, [path, angle], [tf.float32, tf.float32])
        img.set_shape(out_shape)   # tf.py_function loses shape info; restore it
        ang.set_shape([])
        return img, ang

    ds = tf.data.Dataset.from_tensor_slices((paths, angles))
    if training:
        # reshuffle every epoch so batches differ run to run
        ds = ds.shuffle(buffer_size=min(len(paths), 2000), seed=cfg.seed)
    ds = ds.map(_tf_wrapper, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(cfg.train.batch_size)
    # A small fixed prefetch buffer keeps a couple of batches ready without
    # the autotuner over-allocating RAM (relevant on a 16 GB machine).
    ds = ds.prefetch(2)
    if training:
        ds = ds.repeat()  # infinite stream; epoch length set by steps_per_epoch
    return ds

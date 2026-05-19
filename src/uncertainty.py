"""
uncertainty.py
--------------
Monte Carlo (MC) Dropout: turn an ordinary regression network into one that
also reports HOW CONFIDENT it is.

The idea
--------
Dropout randomly switches off neurons. Normally it is ON during training and
OFF at inference. MC Dropout keeps it ON at inference too: we run the SAME
image through the network N times. Because different neurons drop out each
time, we get N slightly different steering predictions.

  - the MEAN of those N predictions  -> the steering angle we report
  - the STD  of those N predictions  -> the model's uncertainty

A small std means "the network is sure". A large std means "different sub-
networks disagree -> the model has not really learned this situation". This is
exactly the signal a self-driving system needs: a model that can say
"I don't know, hand back control".

This is a well-known approximation of Bayesian inference (Gal & Ghahramani,
2016, "Dropout as a Bayesian Approximation"). It only works on models that
actually contain Dropout layers -> the `nvidia_bn` and `mobilenet` variants,
not the plain `nvidia` baseline.

Why a custom layer
------------------
`model.predict(x)` always runs layers in inference mode (dropout OFF). To force
dropout ON we either call the model with `training=True`, or use a Dropout
layer whose `call()` ignores the flag. We use the explicit `training=True`
call path here because it is the clearest and works for any model.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf


def mc_predict(
    model: tf.keras.Model,
    x: np.ndarray,
    n_samples: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run `n_samples` stochastic forward passes with dropout kept ON.

    Args:
        model     : a trained model that contains Dropout layers.
        x         : a batch of preprocessed images, shape (B, H, W, C).
        n_samples : how many forward passes to average over. 20-50 is typical;
                    more = smoother estimate but slower.

    Returns:
        mean : shape (B,) - the steering prediction per image.
        std  : shape (B,) - the uncertainty (prediction spread) per image.
    """
    x = tf.convert_to_tensor(x, dtype=tf.float32)

    preds = []
    for _ in range(n_samples):
        # training=True forces Dropout (and BatchNorm) into stochastic mode.
        y = model(x, training=True)
        preds.append(tf.reshape(y, [-1]).numpy())

    preds = np.stack(preds, axis=0)        # shape (n_samples, B)
    mean = preds.mean(axis=0)              # shape (B,)
    std = preds.std(axis=0)                # shape (B,)
    return mean, std


def mc_predict_dataset(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    n_samples: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply `mc_predict` over a whole tf.data.Dataset, batch by batch.

    Returns:
        means    : (N,) predicted steering for every sample.
        stds     : (N,) uncertainty for every sample.
        y_true   : (N,) the ground-truth steering for every sample.
    """
    all_mean, all_std, all_true = [], [], []

    for images, labels in dataset:
        mean, std = mc_predict(model, images.numpy(), n_samples=n_samples)
        all_mean.append(mean)
        all_std.append(std)
        all_true.append(labels.numpy().ravel())

    return (
        np.concatenate(all_mean),
        np.concatenate(all_std),
        np.concatenate(all_true),
    )


def model_supports_mc_dropout(model: tf.keras.Model) -> bool:
    """
    True if the model contains at least one Dropout layer.

    The plain `nvidia` baseline has none, so MC Dropout is meaningless for it;
    callers use this to skip it gracefully instead of crashing.
    """
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Dropout):
            return True
    return False

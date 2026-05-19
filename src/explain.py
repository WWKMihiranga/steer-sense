"""
explain.py
----------
Grad-CAM (Gradient-weighted Class Activation Mapping) for the steering model.

What it answers
---------------
"WHERE in the image is the model looking when it decides how to steer?"

A model can score a good MAE for the wrong reasons - e.g. by memorising a
lighting quirk or the shape of the sky. Grad-CAM produces a heatmap over the
input image showing which regions most influenced the prediction. For a
trustworthy steering model the hot regions should sit on the road and the lane
markings, not on the sky or the scenery.

How it works (brief)
--------------------
1. Pick the last convolutional layer - its feature maps still keep spatial
   layout ("where things are").
2. Compute the gradient of the model's output (the steering value) with
   respect to those feature maps.
3. Average each feature map's gradient into a single weight: how much that
   map pushes the steering prediction.
4. Take the weighted sum of the feature maps, keep the positive part, and
   upscale it to the image size -> the heatmap.

Grad-CAM was designed for classifiers; for a single-output regression model
the "score" we differentiate is simply the predicted steering value itself.
"""

from __future__ import annotations

import cv2
import numpy as np
import tensorflow as tf


def _last_conv_layer_name(model: tf.keras.Model) -> str:
    """Return the name of the last Conv2D layer in the model."""
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError("No Conv2D layer found - Grad-CAM needs one.")


def compute_gradcam(
    model: tf.keras.Model,
    image: np.ndarray,
    conv_layer_name: str | None = None,
) -> np.ndarray:
    """
    Compute a Grad-CAM heatmap for one preprocessed image.

    Args:
        model           : a trained steering model.
        image           : ONE preprocessed image, shape (H, W, C), values 0-1.
        conv_layer_name : which conv layer to use; defaults to the last one.

    Returns:
        heatmap : float array in [0, 1], same H x W as the input image.
    """
    if conv_layer_name is None:
        conv_layer_name = _last_conv_layer_name(model)

    # Build a sub-model that outputs BOTH the conv feature maps and the final
    # prediction. A Sequential model loaded from disk has not been "called"
    # yet, so model.input / model.output are undefined; we therefore build the
    # graph explicitly from a fresh Input tensor run through every layer.
    inp = tf.keras.Input(shape=model.input_shape[1:])
    conv_out = None
    x = inp
    for layer in model.layers:
        x = layer(x)
        if layer.name == conv_layer_name:
            conv_out = x
    if conv_out is None:
        raise ValueError(f"Layer '{conv_layer_name}' not found in model.")
    grad_model = tf.keras.models.Model(inputs=inp, outputs=[conv_out, x])

    image_tensor = tf.convert_to_tensor(
        image[np.newaxis, ...], dtype=tf.float32
    )

    with tf.GradientTape() as tape:
        conv_values, prediction = grad_model(image_tensor, training=False)
        score = prediction[:, 0]  # the single steering value

    # gradient of the steering value w.r.t. each conv feature map
    grads = tape.gradient(score, conv_values)

    # average gradients over the spatial dims -> one weight per feature map
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))

    # weighted combination of the feature maps
    conv_values = conv_values[0]                          # (h, w, channels)
    heatmap = tf.reduce_sum(conv_values * weights, axis=-1)  # (h, w)

    # keep only positive influence, then normalise to [0, 1]
    heatmap = tf.nn.relu(heatmap)
    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    heatmap = heatmap.numpy()

    # upscale from the small conv grid to the full image size
    heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    return heatmap


def overlay_heatmap(
    image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5
) -> np.ndarray:
    """
    Blend a heatmap over the original image for display.

    Args:
        image   : the preprocessed image (H, W, C), values in [0, 1].
        heatmap : the Grad-CAM heatmap (H, W), values in [0, 1].
        alpha   : heatmap opacity in the blend.

    Returns:
        a uint8 RGB image with the heatmap overlaid.
    """
    img_uint8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)

    heat_uint8 = (np.clip(heatmap, 0, 1) * 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)

    blended = cv2.addWeighted(img_uint8, 1 - alpha, heat_color, alpha, 0)
    return blended

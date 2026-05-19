"""
models.py
---------
Model architectures for steering-angle regression.

Three architectures are provided so Day 3 can benchmark them against each other:

  nvidia      - the original 2016 NVIDIA end-to-end network. This is the
                BASELINE. No regularisation, exactly as the tutorial had it.

  nvidia_bn   - the same network plus BatchNormalization after each conv layer
                and Dropout before the dense head. BatchNorm stabilises and
                speeds up training; Dropout fights overfitting. The original
                repo had Dropout lines but left them ALL commented out.

  mobilenet   - transfer learning: a MobileNetV2 backbone pretrained on
                ImageNet, frozen, with a small regression head on top. Tests
                whether features learned on a huge dataset transfer to this
                tiny one. MobileNetV2 is chosen because it is light enough to
                train comfortably on an M-series Mac with 16 GB RAM.

All models output a SINGLE number: the predicted steering angle.
Loss is mean squared error (this is a regression problem, not classification).
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models


def _input_shape(cfg) -> tuple[int, int, int]:
    return (cfg.image.height, cfg.image.width, cfg.image.channels)


# --------------------------------------------------------------------------
# Baseline: original NVIDIA network
# --------------------------------------------------------------------------
def build_nvidia(cfg) -> tf.keras.Model:
    """The original architecture, kept faithfully as the baseline to beat."""
    model = models.Sequential(name="nvidia")
    model.add(layers.Input(shape=_input_shape(cfg)))
    model.add(layers.Conv2D(24, 5, strides=2, activation="elu"))
    model.add(layers.Conv2D(36, 5, strides=2, activation="elu"))
    model.add(layers.Conv2D(48, 5, strides=2, activation="elu"))
    model.add(layers.Conv2D(64, 3, activation="elu"))
    model.add(layers.Conv2D(64, 3, activation="elu"))
    model.add(layers.Flatten())
    model.add(layers.Dense(100, activation="elu"))
    model.add(layers.Dense(50, activation="elu"))
    model.add(layers.Dense(10, activation="elu"))
    model.add(layers.Dense(1))  # single steering value
    return model


# --------------------------------------------------------------------------
# Baseline + Dropout (for Monte Carlo Dropout uncertainty)
# --------------------------------------------------------------------------
def build_nvidia_drop(cfg) -> tf.keras.Model:
    """
    The exact `nvidia` baseline architecture, with Dropout added before each
    dense layer and nothing else changed.

    Why this variant exists
    -----------------------
    The benchmark showed the plain `nvidia` baseline is the most accurate
    model. But Monte Carlo Dropout uncertainty REQUIRES dropout layers, and
    the baseline has none. BatchNorm (`nvidia_bn`) adds dropout but also
    changes the network in other ways and lost some accuracy.

    `nvidia_drop` is the minimal, fair change: keep the winning architecture
    untouched, add ONLY dropout. This gives us a model that is close to the
    baseline in accuracy AND supports uncertainty estimation - the best of
    both. The dropout layers double as the mechanism MC Dropout samples from.

    Conv layers are deliberately left without dropout: spatial dropout on
    small feature maps tends to hurt, and the dense head is where most
    parameters (and most overfitting risk) live.
    """
    drop = cfg.model.dropout
    model = models.Sequential(name="nvidia_drop")
    model.add(layers.Input(shape=_input_shape(cfg)))
    model.add(layers.Conv2D(24, 5, strides=2, activation="elu"))
    model.add(layers.Conv2D(36, 5, strides=2, activation="elu"))
    model.add(layers.Conv2D(48, 5, strides=2, activation="elu"))
    model.add(layers.Conv2D(64, 3, activation="elu"))
    model.add(layers.Conv2D(64, 3, activation="elu"))
    model.add(layers.Flatten())
    model.add(layers.Dropout(drop))
    model.add(layers.Dense(100, activation="elu"))
    model.add(layers.Dropout(drop))
    model.add(layers.Dense(50, activation="elu"))
    model.add(layers.Dropout(drop))
    model.add(layers.Dense(10, activation="elu"))
    model.add(layers.Dense(1))  # single steering value
    return model


# --------------------------------------------------------------------------
# Improved: NVIDIA + BatchNorm + Dropout
# --------------------------------------------------------------------------
def build_nvidia_bn(cfg) -> tf.keras.Model:
    """
    NVIDIA network with BatchNorm after every conv and Dropout before the head.

    The Dropout layers double as the mechanism for Monte Carlo Dropout
    uncertainty on Day 4: at inference we keep them active and sample.
    """
    drop = cfg.model.dropout
    model = models.Sequential(name="nvidia_bn")
    model.add(layers.Input(shape=_input_shape(cfg)))

    for filters, kernel, stride in [
        (24, 5, 2), (36, 5, 2), (48, 5, 2), (64, 3, 1), (64, 3, 1)
    ]:
        model.add(layers.Conv2D(filters, kernel, strides=stride))
        model.add(layers.BatchNormalization())
        model.add(layers.Activation("elu"))

    model.add(layers.Flatten())
    model.add(layers.Dropout(drop))
    model.add(layers.Dense(100, activation="elu"))
    model.add(layers.Dropout(drop))
    model.add(layers.Dense(50, activation="elu"))
    model.add(layers.Dropout(drop))
    model.add(layers.Dense(10, activation="elu"))
    model.add(layers.Dense(1))
    return model


# --------------------------------------------------------------------------
# Transfer learning: MobileNetV2 backbone
# --------------------------------------------------------------------------
def build_mobilenet(cfg) -> tf.keras.Model:
    """
    MobileNetV2 (ImageNet weights, frozen) + a small regression head.

    MobileNetV2 needs >=96 px inputs and 3 channels, so the 66x200 image is
    resized up inside the model. The backbone stays frozen for speed; Day 3
    can optionally unfreeze the top layers to fine-tune.
    """
    drop = cfg.model.dropout
    inputs = layers.Input(shape=_input_shape(cfg))

    # MobileNetV2 minimum spatial size is 96x96.
    x = layers.Resizing(96, 96)(inputs)
    # ImageNet preprocessing expects inputs in [-1, 1]; ours are in [0, 1].
    x = layers.Rescaling(2.0, offset=-1.0)(x)

    # Try ImageNet weights; fall back to random init if offline (no internet).
    # Transfer learning needs the pretrained weights to be useful, so a
    # warning is printed if the download fails.
    try:
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=(96, 96, 3), include_top=False, weights="imagenet"
        )
    except Exception as exc:  # noqa: BLE001 - any network/IO error
        print(f"  WARNING: could not download ImageNet weights ({exc}).")
        print("  Falling back to randomly-initialised MobileNetV2.")
        print("  Connect to the internet once to cache the real weights.")
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=(96, 96, 3), include_top=False, weights=None
        )
    backbone.trainable = False  # freeze: we only train the head
    x = backbone(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(drop)(x)
    x = layers.Dense(100, activation="elu")(x)
    x = layers.Dropout(drop)(x)
    x = layers.Dense(50, activation="elu")(x)
    outputs = layers.Dense(1)(x)

    return models.Model(inputs, outputs, name="mobilenet")


# --------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------
_BUILDERS = {
    "nvidia": build_nvidia,
    "nvidia_drop": build_nvidia_drop,
    "nvidia_bn": build_nvidia_bn,
    "mobilenet": build_mobilenet,
}


def build_model(cfg) -> tf.keras.Model:
    """Build, compile, and return the model named in the config."""
    name = cfg.model.name
    if name not in _BUILDERS:
        raise ValueError(
            f"Unknown model '{name}'. Choose from: {list(_BUILDERS)}"
        )
    model = _BUILDERS[name](cfg)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.train.learning_rate),
        loss="mse",
        metrics=["mae"],  # mean absolute error is easy to interpret
    )
    return model


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config()
    m = build_model(cfg)
    m.summary()

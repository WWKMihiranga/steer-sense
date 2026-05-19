"""
config.py
---------
Loads configs/config.yaml into a simple attribute-style object so the rest of
the code can write `cfg.train.batch_size` instead of cfg["train"]["batch_size"].

Why a module instead of reading yaml everywhere:
  - one single source of truth
  - one place to set the random seed
  - easy to swap configs from the command line later
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml


class _Section:
    """Turns a nested dict into something with dot-access (cfg.a.b)."""

    def __init__(self, data: dict):
        for key, value in data.items():
            if isinstance(value, dict):
                value = _Section(value)
            setattr(self, key, value)

    def __repr__(self) -> str:  # makes printing a config readable
        return f"_Section({self.__dict__})"


class Config(_Section):
    """Top-level config object. Also exposes the raw dict via `.raw`."""

    def __init__(self, path: str | os.PathLike):
        self.raw = yaml.safe_load(Path(path).read_text())
        super().__init__(self.raw)


def set_global_seed(seed: int) -> None:
    """
    Pin every random source we use so two runs give the same result.
    Reproducibility is a basic expectation for an ML project.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    # TensorFlow is imported lazily so `import config` stays cheap.
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass


def load_config(path: str | os.PathLike = "configs/config.yaml") -> Config:
    """Load the config file and immediately apply the global seed."""
    cfg = Config(path)
    set_global_seed(cfg.seed)
    return cfg


if __name__ == "__main__":
    # Quick sanity check: `python -m src.config`
    c = load_config()
    print("Loaded config OK")
    print("  seed             :", c.seed)
    print("  model            :", c.model.name)
    print("  batch size       :", c.train.batch_size)
    print("  samples per bin  :", c.data.samples_per_bin)

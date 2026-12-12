"""Shared utilities: seeding, directory setup, callbacks, and class weights."""
import os
import random
from pathlib import Path
from typing import List

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight


def set_seed(seed: int) -> None:
    """Ensures reproducible results across Python, NumPy, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def ensure_dirs(*paths: Path) -> None:
    """Creates directories if they do not exist."""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def get_callbacks(ckpt_path: Path, patience: int = 3) -> List[tf.keras.callbacks.Callback]:
    """Standard training callbacks: checkpointing, early stopping, LR reduction."""
    return [
        tf.keras.callbacks.CSVLogger(str(ckpt_path.with_suffix(".csv"))),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path.parent / (ckpt_path.stem + "_epoch_{epoch:02d}.keras")),
            save_freq="epoch",
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            save_best_only=True,
            monitor="val_accuracy",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            verbose=1,
        ),
    ]


def get_class_weights(train_labels: np.ndarray) -> dict:
    """Calculates weights to handle class imbalance (e.g., 152 vs 3209 images)."""
    classes = np.unique(train_labels)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_labels
    )
    return dict(zip(classes, weights))

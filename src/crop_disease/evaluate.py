"""Evaluate a checkpoint on a named partition of the frozen manifest."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from .config import Config
from .data import build_datasets
from .splits import load_splits


def evaluate(cfg: Config, split="test", model_path=None, output=None):
    model_path = model_path or cfg.best_model_path
    output = output or cfg.reports_dir / split
    output.mkdir(parents=True, exist_ok=True)
    _, validation, test, names, _ = build_datasets(cfg)
    stored_names = (model_path.parent / "class_names.txt").read_text(encoding="utf-8").splitlines()
    if names != stored_names:
        raise ValueError("Model class order differs from dataset")
    model = tf.keras.models.load_model(model_path, compile=False)
    y_true, y_pred, confidence, losses = [], [], [], []
    for images, labels in (validation if split == "validation" else test):
        probs = model(images, training=False)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(probs, axis=1))
        confidence.extend(np.max(probs, axis=1))
        losses.extend(tf.keras.losses.sparse_categorical_crossentropy(labels, probs).numpy())
    ids = list(range(len(names)))
    report = classification_report(y_true, y_pred, labels=ids, target_names=names,
                                   output_dict=True, zero_division=0)
    metrics = dict(split=split, checkpoint=str(model_path), samples=len(y_true),
                   loss=float(np.mean(losses)), accuracy=report["accuracy"], report=report)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output / "classification_report.txt").write_text(
        classification_report(y_true, y_pred, labels=ids, target_names=names, digits=4,
                              zero_division=0), encoding="utf-8")
    _, splits = load_splits(cfg)
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "actual", "predicted", "confidence"])
        for path, actual, predicted, score in zip(splits[split], y_true, y_pred, confidence, strict=True):
            writer.writerow([path, names[actual], names[predicted], float(score)])
    matrix = confusion_matrix(y_true, y_pred, labels=ids)
    np.savetxt(output / "confusion_matrix.csv", matrix, fmt="%d", delimiter=",")
    fig, ax = plt.subplots(figsize=(14, 12))
    ConfusionMatrixDisplay(matrix, display_labels=names).plot(ax=ax, cmap="Blues", colorbar=False,
                                                              xticks_rotation=90, values_format="d")
    ax.set_title(f"Earthworm · {split.capitalize()} set")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=140)
    plt.close(fig)
    print(f"{split}: {len(y_true)} images, loss {metrics['loss']:.4f}, accuracy {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Config.data_dir)
    parser.add_argument("--model", type=Path, default=Config.best_model_path)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evaluate(Config(data_dir=args.data_dir), args.split, args.model, args.output)

"""Inference script: predicts the class of a single image."""
import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf

from .config import Config


def predict(img_path: Path, cfg: Config) -> None:
    print(f"Loading model from {cfg.best_model_path}...")
    model = tf.keras.models.load_model(cfg.best_model_path, compile=False)

    # Load class names
    class_names_path = cfg.models_dir / "class_names.txt"
    if not class_names_path.exists():
        raise FileNotFoundError(f"Class names file not found at {class_names_path}")
    class_names = class_names_path.read_text().splitlines()

    # Preprocess image
    img = tf.io.decode_image(tf.io.read_file(str(img_path)), channels=3, expand_animations=False)
    img_array = tf.image.resize(img, cfg.img_size)[None, ...]

    # Predict
    preds = model(img_array, training=False).numpy()[0]
    if len(class_names) != len(preds):
        raise ValueError("Class names and model outputs differ in length")
    top_3_idx = np.argsort(preds)[-3:][::-1]

    print(f"\nPredictions for {img_path.name}:")
    for idx in top_3_idx:
        confidence = float(preds[idx]) * 100
        print(f"  {class_names[idx]}: {confidence:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True, help="Path to image file")
    parser.add_argument("--model", type=Path, default=Config.best_model_path)
    args = parser.parse_args()
    predict(args.image, Config(models_dir=args.model.parent, best_model_path=args.model))

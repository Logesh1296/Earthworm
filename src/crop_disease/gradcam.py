"""Visualize the saved classifier's predicted class on the final feature map."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from .config import Config


def generate_gradcam(img_path: Path, cfg: Config, model_path=None, output=None):
    model_path = model_path or cfg.best_model_path
    model = tf.keras.models.load_model(model_path, compile=False)
    names = (model_path.parent / "class_names.txt").read_text(encoding="utf-8").splitlines()
    pooling, classifier = model.layers[-2:]
    features = tf.keras.Model(model.inputs, pooling.input)
    image = tf.io.decode_image(tf.io.read_file(str(img_path)), channels=3, expand_animations=False)
    image = tf.image.resize(image, cfg.img_size)
    activations = features(image[None, ...], training=False)
    with tf.GradientTape() as tape:
        tape.watch(activations)
        pooled = pooling(activations)
        logits = pooled @ classifier.kernel + classifier.bias
        index = tf.argmax(logits[0])
        score = logits[0, index]
    grads = tape.gradient(score, activations)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    heat = tf.nn.relu(tf.reduce_sum(activations * weights, axis=-1))[0]
    heat = tf.math.divide_no_nan(heat, tf.reduce_max(heat))
    heat = tf.image.resize(heat[..., None], cfg.img_size)[..., 0]
    image = np.clip(image.numpy() / 255, 0, 1)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax in axes:
        ax.imshow(image)
        ax.axis("off")
    axes[0].set_title("Input")
    axes[1].imshow(heat, cmap="inferno", alpha=0.45, vmin=0, vmax=1)
    axes[1].set_title("Grad-CAM")
    fig.suptitle(f"Prediction: {names[int(index)]}")
    fig.tight_layout()
    output = output or cfg.figures_dir / f"gradcam_{img_path.stem}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=120)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Config.best_model_path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    generate_gradcam(args.image, Config(), args.model, args.output)

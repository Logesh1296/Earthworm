"""Model architecture and fine-tuning logic."""
import tensorflow as tf

from .config import Config


def build_augmentation() -> tf.keras.Sequential:
    """Data augmentation block to prevent overfitting."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.2),
        tf.keras.layers.RandomContrast(0.2),
    ], name="data_augmentation")


def build_frozen_model(cfg: Config) -> tf.keras.Model:
    """Stage 1: MobileNetV2 base + Augmentation + GAP + Dense head."""
    inputs = tf.keras.Input(shape=(*cfg.img_size, 3))

    # 1. Augmentation (only active during training)
    x = build_augmentation()(inputs)

    # 2. Preprocessing (MobileNetV2 specific scaling)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    # 3. Base Model (Frozen)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*cfg.img_size, 3),
        include_top=False,
        weights="imagenet",
        name="backbone",
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    # 4. Classification Head
    outputs = tf.keras.layers.Dense(cfg.num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="plant_disease_model")
    return model


def compile_model(model: tf.keras.Model, learning_rate: float) -> None:
    """Standard compilation for classification."""
    model.compile(
        jit_compile=False,
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def unfreeze_for_finetuning(model: tf.keras.Model, cfg: Config) -> None:
    """Stage 2: Unfreezes the top N layers of the base model."""
    base_model = model.get_layer("backbone")
    base_model.trainable = True

    # Freeze all layers except the last `unfreeze_layers`
    for layer in base_model.layers[:-cfg.unfreeze_layers]:
        layer.trainable = False

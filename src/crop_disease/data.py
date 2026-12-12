"""Stream RGB images and sparse labels from the frozen grouped manifest."""
import numpy as np
import tensorflow as tf

from .config import Config
from .splits import load_splits


def build_datasets(cfg: Config):
    names, splits = load_splits(cfg)
    class_ids = {name: i for i, name in enumerate(names)}

    def labels(paths):
        return np.asarray([class_ids[p.split("/", 1)[0]] for p in paths], dtype=np.int32)

    def decode(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        return tf.image.resize(image, cfg.img_size), label

    def stream(paths, training=False):
        dataset = tf.data.Dataset.from_tensor_slices(
            ([str(cfg.data_dir / p) for p in paths], labels(paths))
        )
        if training:
            dataset = dataset.shuffle(len(paths), seed=cfg.seed)
        return dataset.map(decode, num_parallel_calls=4).batch(cfg.batch_size).prefetch(1)

    return (stream(splits["train"], training=True), stream(splits["validation"]),
            stream(splits["test"]), names, labels(splits["train"]))

"""Training pipeline regression checks using small, generated images."""
import tempfile
import unittest
from pathlib import Path
import json
from unittest.mock import patch

import numpy as np
from PIL import Image

try:
    import tensorflow as tf
except ImportError:
    tf = None


@unittest.skipIf(tf is None, "Install the training dependencies for these checks")
class TrainingTests(unittest.TestCase):
    def test_two_stage_checkpoints_and_provenance(self):
        from src.crop_disease.config import Config
        from src.crop_disease.train import train

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = Config(models_dir=root, reports_dir=root, figures_dir=root,
                         best_model_path=root/"best.keras", final_model_path=root/"final.keras")
            (root/"grouped_split_manifest.json").write_text("{}")
            x = tf.keras.Input((4,4,3))
            inner = tf.keras.Input((4,4,3))
            backbone = tf.keras.Model(inner, tf.keras.layers.Conv2D(4,1)(inner), name="backbone")
            backbone.trainable = False
            features = tf.keras.layers.GlobalAveragePooling2D()(backbone(x))
            model = tf.keras.Model(x, tf.keras.layers.Dense(2, activation="softmax")(features))
            labels = np.array([0,1,0,1])
            ds = tf.data.Dataset.from_tensor_slices((tf.ones((4,4,4,3)), labels)).batch(2)
            fixtures = (ds, ds, ds, ["a", "b"], labels)
            with patch("src.crop_disease.train.build_datasets", return_value=fixtures), patch(
                    "src.crop_disease.train.build_frozen_model", return_value=model):
                train(cfg)
            self.assertEqual(tf.keras.models.load_model(cfg.best_model_path).output_shape, (None,2))
            self.assertEqual(json.loads((root/"run.json").read_text())["initial_epoch"], 0)
            self.assertTrue((root/"best_finetune_epoch_01.keras").is_file())

    def test_resize_parity(self):
        from src.crop_disease.serving import preprocess
        from io import BytesIO
        image = np.random.default_rng(42).integers(256, size=(39, 61, 3), dtype=np.uint8)
        for image_format in ("JPEG", "PNG"):
            with self.subTest(image_format=image_format):
                encoded = BytesIO()
                Image.fromarray(image).save(encoded, format=image_format)
                payload = encoded.getvalue()
                reference = tf.io.decode_image(payload, channels=3, expand_animations=False)
                expected = tf.image.resize(reference, [224, 224]).numpy()
                np.testing.assert_allclose(preprocess(payload)[0], expected, atol=0.002, rtol=0)

    def test_group_integrity(self):
        from src.crop_disease.splits import grouped_split
        from src.crop_disease.config import Config
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "crop").mkdir()
            paths = [f"crop/{i}___leaf{i}.jpg" for i in range(24)]
            for i, p in enumerate(paths):
                (root / p).write_bytes(bytes([i]))
            (root / paths[1]).write_bytes((root / paths[0]).read_bytes())
            leaf_map = {"leaf1": ["crop:::1"], "leaf2": ["crop:::1"]}
            cfg = Config(data_dir=root)
            parts, _ = grouped_split(cfg, paths, leaf_map)
            owners = {p: part for part, files in parts.items() for p in files}
            self.assertEqual(len(owners), len(paths))
            self.assertEqual(len({owners[p] for p in paths[:3]}), 1)
            self.assertEqual(parts, grouped_split(cfg, paths, leaf_map)[0])

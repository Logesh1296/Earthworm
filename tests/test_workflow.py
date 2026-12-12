import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from scripts.download_data import prepare
from src.crop_disease.api import app
from src.crop_disease.serving import MAX_BYTES, Predictor, preprocess


def png(array):
    data = io.BytesIO()
    Image.fromarray(array).save(data, format="PNG")
    return data.getvalue()


class InputTests(unittest.TestCase):
    def test_constant_rgb(self):
        result = preprocess(png(np.full((1, 3, 3), 127, dtype=np.uint8)))
        self.assertEqual(result.shape, (1, 224, 224, 3))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result, 127)

    def test_oversized_pixels(self):
        with patch("src.crop_disease.serving.MAX_PIXELS", 8):
            with self.assertRaises(ValueError):
                preprocess(png(np.zeros((3, 3, 3), dtype=np.uint8)))

    def test_bundle_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "metadata.json").write_text(json.dumps({"model_sha256": "mismatch"}))
            (path / "model.tflite").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                Predictor(path)

    def test_existing_dataset_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            sentinel = path / "original"
            sentinel.write_bytes(b"unchanged")
            with self.assertRaises(FileExistsError):
                prepare(path)
            self.assertEqual(sentinel.read_bytes(), b"unchanged")

    def test_http_errors_and_health(self):
        with patch("src.crop_disease.api.Predictor") as factory:
            model = factory.return_value
            model.version = "fixture"
            model.predict.side_effect = ValueError("Invalid image")
            with TestClient(app) as client:
                self.assertEqual(client.get("/health").json()["model_sha256"], "fixture")
                self.assertEqual(client.post("/predict", content=b"bytes").status_code, 415)
                headers = {"content-type": "image/png"}
                self.assertEqual(client.post("/predict", headers=headers, content=b"x").status_code, 422)
                self.assertEqual(client.post("/predict", headers=headers,
                                             content=b"x" * (MAX_BYTES + 1)).status_code, 413)

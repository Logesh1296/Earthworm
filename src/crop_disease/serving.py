"""CPU inference for the versioned Earthworm LiteRT bundle."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from threading import Lock

import numpy as np
import simplejpeg
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, UnidentifiedImageError


MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 12_000_000


def preprocess(data):
    """Resize RGB at half-pixel centers, matching tf.image.resize bilinear."""
    try:
        with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as image:
            if image.width * image.height > MAX_PIXELS or getattr(image, "n_frames", 1) != 1:
                raise ValueError("Provide one image of at most 12 megapixels")
            if image.format == "JPEG":
                rgb = simplejpeg.decode_jpeg(data, colorspace="RGB", fastdct=True, fastupsample=False)
            else:
                rgb = np.asarray(image.convert("RGB"))
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise ValueError("Provide a decodable JPEG or PNG") from error

    def axis(size):
        position = (np.arange(224, dtype=np.float32) + 0.5) * (size / 224) - 0.5
        position = np.clip(position, 0, size - 1)
        low = position.astype(np.int32)
        return low, np.minimum(low + 1, size - 1), (position - low).astype(np.float32)

    y, y1, wy = axis(rgb.shape[0])
    x, x1, wx = axis(rgb.shape[1])
    def horizontal(row):
        left = rgb[row[:, None], x].astype(np.float32)
        right = rgb[row[:, None], x1].astype(np.float32)
        return left + (right - left) * wx[None, :, None]
    top, bottom = horizontal(y), horizontal(y1)
    return (top + (bottom - top) * wy[:, None, None])[None]


class Predictor:
    def __init__(self, directory: Path):
        metadata = json.loads((directory / "metadata.json").read_text())
        model = (directory / "model.tflite").read_bytes()
        self.version = hashlib.sha256(model).hexdigest()
        if self.version != metadata["model_sha256"]:
            raise ValueError("Model checksum differs from bundle metadata")
        self.names = metadata["classes"]
        self.runtime = Interpreter(model_content=model, num_threads=2)
        self.runtime.allocate_tensors()
        inp, = self.runtime.get_input_details()
        out, = self.runtime.get_output_details()
        if (list(inp["shape"]) != [1,224,224,3] or list(out["shape"]) != [1,15]
                or inp["dtype"] != np.float32 or out["dtype"] != np.float32
                or len(self.names) != 15 or len(set(self.names)) != 15):
            raise ValueError("Invalid Earthworm model signature or classes")
        self.input, self.output = inp["index"], out["index"]
        self.lock = Lock()

    def predict(self, data):
        pixels = preprocess(data)
        with self.lock:
            self.runtime.set_tensor(self.input, pixels)
            self.runtime.invoke()
            scores = self.runtime.get_tensor(self.output)[0]
        return {"model_sha256": self.version, "predictions": [
            {"label": self.names[i], "score": float(scores[i])}
            for i in np.argsort(-scores)[:3]
        ]}

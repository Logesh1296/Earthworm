"""Check a live local API against the evaluated Keras model on validation images."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

import numpy as np
import tensorflow as tf


def check(url, bundle, model_path, data_dir, output):
    evidence = json.loads((bundle / "benchmark.json").read_text())
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != evidence["source_sha256"]:
        raise ValueError("Reference model differs from exported source")
    with urlopen(url + "/health", timeout=10) as response:
        if json.load(response)["model_sha256"] != evidence["model_sha256"]:
            raise ValueError("The live service is serving a different model")
    model = tf.keras.models.load_model(model_path, compile=False)
    names = evidence["classes"]
    timings, agreements, max_error = [], 0, 0.
    for relative in evidence["validation_paths"]:
        data = (data_dir / relative).read_bytes()
        image = tf.io.decode_image(data, channels=3, expand_animations=False)
        expected = model(tf.image.resize(image, [224,224])[None], training=False).numpy()[0]
        mime = "image/png" if data.startswith(b"\x89PNG") else "image/jpeg"
        req = Request(url + "/predict", data=data, headers={"Content-Type": mime})
        start = perf_counter()
        with urlopen(req, timeout=30) as response:
            result = json.load(response)
        timings.append((perf_counter() - start) * 1000)
        if result["model_sha256"] != evidence["model_sha256"]:
            raise ValueError("Model changed during check")
        ranked = result["predictions"]
        if len(ranked) != 3 or len({p["label"] for p in ranked}) != 3:
            raise ValueError("Invalid prediction count")
        scores = [p["score"] for p in ranked]
        if sorted(scores, reverse=True) != scores or not all(0 <= s <= 1 for s in scores):
            raise ValueError("Invalid ranked probabilities")
        agreements += ranked[0]["label"] == names[int(expected.argmax())]
        for item in ranked:
            delta = abs(float(expected[names.index(item["label"])]) - item["score"])
            max_error = max(max_error, delta)
    stats = dict(samples=len(timings), top1_agreements=int(agreements),
                 max_reported_score_delta=max_error, p50_request_ms=float(np.median(timings)),
                 p95_request_ms=float(np.percentile(timings,95)), model_sha256=evidence["model_sha256"])
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(stats, indent=2))
    print(stats)
    if agreements != len(timings) or max_error > 0.01:
        raise ValueError("HTTP parity check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--bundle", type=Path, default=Path("models/deployment"))
    parser.add_argument("--model", type=Path, default=Path("models/full-resumed/best_model.keras"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/PlantVillage"))
    parser.add_argument("--output", type=Path, default=Path("reports/deployment/http.json"))
    args = parser.parse_args()
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(2)
    check(args.url, args.bundle, args.model, args.data_dir, args.output)

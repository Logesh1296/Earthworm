"""Export the selected Keras classifier and verify it on validation images."""
import argparse
import hashlib
import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(model_path, destination, manifest_path, data_dir, float16=False):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    names = (model_path.parent / "class_names.txt").read_text().splitlines()
    manifest = json.loads(manifest_path.read_text())
    if names != manifest["settings"]["classes"]:
        raise ValueError("Class order mismatch")
    model = tf.keras.models.load_model(model_path, compile=False)
    spec = tf.TensorSpec([1, 224, 224, 3], tf.float32, name="pixels")
    infer = tf.function(lambda x: model(x, training=False), input_signature=[spec])
    frozen = convert_variables_to_constants_v2(infer.get_concrete_function())
    converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen])
    if float16:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    artifact = converter.convert()
    runtime = Interpreter(model_content=artifact, num_threads=2)
    runtime.allocate_tensors()
    inp = runtime.get_input_details()[0]["index"]
    out = runtime.get_output_details()[0]["index"]
    paths = [p for n in names for p in
             [v for v in manifest["splits"]["validation"] if v.split("/")[0] == n][:3]]
    if len(paths) != 3 * len(names):
        raise ValueError("Insufficient validation coverage")
    maximum, agreements = 0., 0
    elapsed = {"keras": [], "lite": []}
    for path in paths:
        image = tf.io.decode_image(tf.io.read_file(str(data_dir / path)), channels=3,
                                   expand_animations=False)
        pixels = tf.image.resize(image, [224, 224])[None].numpy()
        infer(pixels).numpy()
        runtime.set_tensor(inp, pixels)
        runtime.invoke()
        start = time.perf_counter()
        expected = infer(pixels).numpy()
        elapsed["keras"].append(1000 * (time.perf_counter() - start))
        start = time.perf_counter()
        runtime.set_tensor(inp, pixels)
        runtime.invoke()
        actual = runtime.get_tensor(out)
        elapsed["lite"].append(1000 * (time.perf_counter() - start))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0.01)
        maximum = max(maximum, float(np.max(np.abs(actual - expected))))
        agreements += int(np.argmax(actual) == np.argmax(expected))
    if agreements != len(paths):
        raise ValueError("Top class changed in validation sample")
    metadata = dict(classes=names, architecture="MobileNetV2", input_shape=[1,224,224,3],
                    input_range=[0,255], source_sha256=sha(model_path),
                    manifest_sha256=sha(manifest_path), model_sha256=hashlib.sha256(artifact).hexdigest(),
                    weights="float16" if float16 else "float32", output="softmax", tensorflow=tf.__version__)
    evidence = dict(samples=len(paths), validation_paths=paths, top1_agreements=agreements,
                    max_abs_error=maximum, keras_bytes=model_path.stat().st_size,
                    lite_bytes=len(artifact), platform=platform.platform(), device="CPU",
                    lite_threads=2, input="pre-resized batch of one, warm calls",
                    latency_ms={k:dict(p50=float(np.median(v)),p95=float(np.percentile(v,95)))
                                for k,v in elapsed.items()}, **metadata)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        (bundle / "model.tflite").write_bytes(artifact)
        for file, value in [("metadata.json", metadata), ("benchmark.json", evidence)]:
            (bundle / file).write_text(json.dumps(value, indent=2))
        bundle.rename(destination)
    print(destination, evidence["latency_ms"], maximum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("reports/grouped_split_manifest.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/PlantVillage"))
    parser.add_argument("--float16", action="store_true", help="Evaluate a float16-weight candidate")
    args = parser.parse_args()
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(2)
    export(args.model, args.output, args.manifest, args.data_dir, args.float16)

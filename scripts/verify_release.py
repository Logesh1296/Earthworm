"""Check the evaluated release against the local data, model and split."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset_digest(root, paths):
    digest = hashlib.sha256()
    ordered = sorted(paths)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for path, content in zip(ordered, pool.map(lambda p: sha(root / p), ordered)):
            digest.update(f"{content}  {path}\n".encode())
    return digest.hexdigest()


def verify(full=False):
    release = json.loads(Path("docs/release.json").read_text())
    for name, expected in release["artifacts"].items():
        if sha(Path(name)) != expected:
            raise ValueError(f"Release checksum mismatch: {name}")
    split = json.loads(Path("reports/grouped_split_manifest.json").read_text())["splits"]
    paths = [p for subset in split.values() for p in subset]
    if len(set(paths)) != len(paths):
        raise ValueError("Repeated file in split")
    if full and dataset_digest(Path("data/PlantVillage"), paths) != release["dataset_sha256"]:
        raise ValueError("Dataset content differs from evaluated release")
    print("Release verification passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Also hash each source image")
    verify(parser.parse_args().full)

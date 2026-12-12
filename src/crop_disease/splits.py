"""Prepare deterministic PlantVillage partitions using physical-leaf evidence."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .config import Config

LEAF_MAP_URL = (
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/"
    "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/leaf-map.json"
)
LEAF_MAP_SHA256 = "3b4b253683c6911744959a3870a92509b1faa1ee34e9f8585e21d0fe6337a25b"
EXTENSIONS = {".jpg", ".jpeg", ".gif", ".bmp", ".png"}


def inventory(cfg):
    names = sorted(p.name for p in cfg.data_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    paths = sorted(p.relative_to(cfg.data_dir).as_posix() for name in names
                   for p in (cfg.data_dir / name).rglob("*") if p.suffix.lower() in EXTENSIONS)
    return names, paths


def class_key(name):
    return re.sub("[^a-z0-9]", "", name.lower())


def grouped_split(cfg, paths, leaf_map):
    # Union evidence transitively, including duplicates with different camera names.
    parents = list(range(len(paths)))
    owners = {}

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def digest(p):
        return hashlib.sha256((cfg.data_dir / p).read_bytes()).hexdigest()

    matched = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (p, sha) in enumerate(zip(paths, pool.map(digest, paths))):
            label, filename = p.split("/", 1)
            camera = Path(filename).stem.split("___")[-1].strip().lower()
            mapped = [v for v in leaf_map.get(camera, [])
                      if class_key(v.split(":::")[0]) == class_key(label)]
            matched += bool(mapped)
            # Some camera names explicitly track a leaf over multiple days.
            subject = re.sub(r"\s+day\s+\d+.*$", "", camera, flags=re.I)
            keys = [("content", sha), ("subject", label, subject)]
            keys.extend(("leaf", v) for v in mapped)
            for key in keys:
                previous = owners.setdefault(key, i)
                parents[root(i)] = root(previous)

    classes = defaultdict(lambda: defaultdict(list))
    group_labels = {}
    for i, p in enumerate(paths):
        group = root(i)
        label = p.split("/", 1)[0]
        # Keep even cross-label duplicates together.
        classes[group_labels.setdefault(group, label)][group].append(p)

    rng = random.Random(cfg.seed)
    fractions = [1 - cfg.val_split - cfg.test_split, cfg.val_split, cfg.test_split]
    splits = {k: [] for k in ("train", "validation", "test")}
    for mapping in classes.values():
        groups = list(mapping.values())
        rng.shuffle(groups)
        groups.sort(key=len, reverse=True)
        size = sum(map(len, groups))
        remaining = [size * f for f in fractions]
        for members in groups:
            index = max(range(3), key=remaining.__getitem__)
            splits[list(splits)[index]].extend(members)
            remaining[index] -= len(members)
    return splits, {"mapped_images": matched, "groups": len(group_labels)}


def load_splits(cfg):
    names, paths = inventory(cfg)
    if len(names) != cfg.num_classes:
        raise ValueError(f"Expected {cfg.num_classes} classes, found {names}")
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    output = cfg.reports_dir / "grouped_split_manifest.json"
    settings = dict(seed=cfg.seed, val_split=cfg.val_split, test_split=cfg.test_split,
                    classes=names, leaf_map_sha256=LEAF_MAP_SHA256, version=1)
    if output.exists():
        saved = json.loads(output.read_text(encoding="utf-8"))
        if saved["settings"] != settings or sorted(p for v in saved["splits"].values() for p in v) != paths:
            raise ValueError(f"Grouped manifest and dataset configuration differ: {output}")
        return names, saved["splits"]

    cache = cfg.reports_dir / "leaf-map.json"
    if cache.exists():
        raw = cache.read_bytes()
    else:
        with urlopen(LEAF_MAP_URL, timeout=90) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != LEAF_MAP_SHA256:
        raise ValueError("PlantVillage leaf map checksum mismatch")
    if not cache.exists():
        cache.write_bytes(raw)
    splits, counts = grouped_split(cfg, paths, json.loads(raw))
    with NamedTemporaryFile("w", dir=output.parent, encoding="utf-8", delete=False) as f:
        json.dump(dict(settings=settings, evidence=counts, splits=splits), f, indent=2)
        tmp = Path(f.name)
    tmp.replace(output)
    return names, splits


if __name__ == "__main__":
    _, partitions = load_splits(Config())
    print({k: len(v) for k, v in partitions.items()})

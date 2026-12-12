"""Prepare the 15-class Kaggle subset without overwriting existing data."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


def prepare(destination, source=None):
    if destination.exists():
        raise FileExistsError(f"Dataset already exists at {destination}")
    if source is None:
        import kagglehub
        source = Path(kagglehub.dataset_download("emmarex/plantdisease"))
    names = json.loads((Path(__file__).resolve().parents[1] / "docs/release.json").read_text())["classes"]
    roots = [source, source / "PlantVillage"]
    root = next((p for p in roots if all((p / n).is_dir() for n in names)), None)
    if root is None:
        raise ValueError("Pass --source pointing to the folder containing the 15 class directories")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "PlantVillage"
        for name in names:
            shutil.copytree(root / name, staged / name)
        staged.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--destination", type=Path, default=Path("data/PlantVillage"))
    args = parser.parse_args()
    prepare(args.destination, args.source)

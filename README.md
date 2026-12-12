# Earthworm

Earthworm classifies pepper, potato and tomato leaf photographs into 15 crop-health classes. It uses MobileNetV2 with ImageNet initialization, grouped data partitions and a CPU inference service.

| Held-out test result | Value |
|---|---:|
| Images | 3,089 |
| Correct classifications | 2,865 |
| Accuracy | 92.75% |
| Macro F1 | 0.9183 |
| Weighted F1 | 0.9270 |
| Mean cross-entropy | 0.2343 |

The test partition was evaluated after checkpoint selection. Tomato early blight recall was 70.47%. These measurements describe the Keras model on the grouped PlantVillage subset. Field photographs and unsupported crops require separate validation. [Classification report](reports/test/classification_report.txt) · [Confusion matrix](reports/test/confusion_matrix.png) · [Model card](docs/MODEL_CARD.md)

## Architecture

```text
PlantVillage class folders
  → leaf-grouped split manifest
  → streamed RGB batches (224 × 224)
  → training augmentation and MobileNetV2 pixel scaling
  → MobileNetV2 backbone → global average pooling → 15 scores
  → validation-selected Keras checkpoint
  → verified float32 LiteRT bundle → local FastAPI service
```

All commands below run from the project root in Linux, including Ubuntu on WSL2. Training used Python 3.11.18, TensorFlow 2.21.0 and an RTX 2050 with 4 GB VRAM. A working directory with sufficient space for TensorFlow, CUDA libraries, images and epoch checkpoints is required.

## Training environment and data

```bash
python3.11 -m venv .venv_wsl
.venv_wsl/bin/python -m pip install -r requirements-wsl-lock.txt
.venv_wsl/bin/python -m pip check
```

The lock file captures installed versions from the verified WSL environment, including NVIDIA libraries. For a CPU training environment, install `requirements.txt` and invoke your environment's Python directly. For local serving, use the smaller environment below.

Use the 15-class [PlantVillage subset on Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease). Prepare an extracted copy from a folder containing the class directories, or its parent. The helper validates the directory names, stages a copy and refuses to overwrite an existing destination.

```bash
.venv_wsl/bin/python scripts/download_data.py --source /path/to/extracted-data
bash scripts/wsl-python.sh -m src.crop_disease.splits
```

With the dataset already at `data/PlantVillage`, run only the second command. For an optional Kaggle download, install `kagglehub` and omit `--source`. The first split build fetches the pinned upstream leaf map. Model construction may download ImageNet weights.

The seed-42 split has 14,441 training, 3,108 validation and 3,089 test images. The loader keeps byte-identical images, matched leaf identifiers and known repeat-day subjects together. It streams raw RGB pixels and computes class weights from training labels. Preserve `reports/grouped_split_manifest.json` with checkpoints. The release inventory fingerprints the exact input collection. [Release inventory](docs/release.json)

## Train, evaluate and inspect

```bash
# One epoch per stage, batch size four
bash scripts/wsl-python.sh -m src.crop_disease.train --output-dir models/smoke
bash scripts/wsl-python.sh -m src.crop_disease.evaluate --split validation --model models/smoke/best_model.keras --output reports/new-validation

# Up to ten epochs per stage in a fresh directory
bash scripts/wsl-python.sh -m src.crop_disease.train --epochs-head 10 --epochs-finetune 10 --output-dir models/new-full
bash scripts/wsl-python.sh -m src.crop_disease.predict --model models/new-full/best_model.keras --image leaf.jpg
bash scripts/wsl-python.sh -m src.crop_disease.gradcam --model models/new-full/best_model.keras --image leaf.jpg --output reports/figures/leaf.png
```

Stage 1 trains the head with Adam at 0.001. Stage 2 fine-tunes the last 30 backbone layers at 0.00001. Augmentation runs during training. The backbone uses inference-mode batch normalization. Each stage saves per-epoch models, a validation-accuracy winner and CSV metrics. Early stopping follows validation loss. The overall winner is copied to `best_model.keras`. New runs also write `run.json` with configuration, software versions, revision and input hashes. Execution settings are in `src/crop_disease/config.py` and the CLI.

For the evaluated release the frozen stage resumed from epoch 2 with 7,222 optimizer steps restored. Use this pattern after a head-stage interruption. Choose a fresh output directory and set the completed epoch explicitly.

```bash
bash scripts/wsl-python.sh -m src.crop_disease.train --resume-head models/full/best_head_epoch_02.keras --initial-epoch 2 --epochs-head 10 --epochs-finetune 10 --output-dir models/recovered
```

Omitting `--initial-epoch` with `--resume-head` starts fine-tuning directly. Restarting resets shuffle sequences and callback counters. Validate on the validation partition during development. For a finalized experimental checkpoint the test entry point is `python -m src.crop_disease.evaluate --split test --model PATH --output OUTPUT_DIR`. The published release metrics are already in `reports/test`.

## Export and serve locally

The evaluated model is locally stored at `models/full-resumed/best_model.keras`, beside its ordered `class_names.txt`. A new checkout needs a trained checkpoint and its class file to export, or an existing deployment bundle to serve.

```bash
.venv_wsl/bin/python -m src.crop_disease.export --model models/full-resumed/best_model.keras --output models/deployment
python3.11 -m venv .venv-api
.venv-api/bin/python -m pip install -r requirements-serving.txt
EARTHWORM_BUNDLE=models/deployment .venv-api/bin/python -m uvicorn src.crop_disease.api:app --host 127.0.0.1 --port 8000 --workers 1 --limit-concurrency 8
```

Export checks 3 validation samples per class, requires matching top-1 predictions and a maximum absolute score error of 0.01 on identical tensors. It publishes the bundle into a fresh output directory only after those checks pass. The service verifies the model checksum and tensor shapes at startup. Use a single interpreter per worker. Inference is serialized within that worker.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H 'Content-Type: image/jpeg' --data-binary @leaf.jpg http://127.0.0.1:8000/predict
```

Interactive API documentation is at `/docs`. Send a single JPEG or PNG of at most 8 MiB and 12 megapixels. The response includes the model digest and three ranked labels and scores. Unsupported media returns 415, oversized bodies return 413 and invalid images return 422. [Operations and benchmarks](docs/OPERATIONS.md)

## Engineering checks

```bash
.venv_wsl/bin/python -m unittest discover -s tests -v
.venv_wsl/bin/python scripts/verify_release.py --full
```

Release verification expects the original evaluated artifacts at the paths in the release inventory. A fresh training run has a different identity. The test suite also works with serving dependencies and `httpx==0.29.0` alone, with training-specific checks skipped. CI defines separate Linux training and serving jobs for pushes and pull requests.

## Project guide

- [Research paper with methods, error analysis and deployment results](docs/PAPER.md)
- [Model card and attribution](docs/MODEL_CARD.md)
- [Measured portfolio contributions](docs/PORTFOLIO.md)
- [Engineering status and run history](docs/PROJECT_STATUS.md)
- [Deployment, monitoring and rollback](docs/OPERATIONS.md)

Original Earthworm code is licensed under [MIT](LICENSE). Datasets, virtual environments, credentials, checkpoints and local run logs are excluded from Git.

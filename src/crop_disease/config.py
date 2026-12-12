"""Configuration values for training, evaluation, and inference."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    # System
    seed: int = 42

    # Data
    img_size: tuple = (224, 224)  # 224 is standard for MobileNetV2
    batch_size: int = 4
    num_classes: int = 15
    val_split: float = 0.15
    test_split: float = 0.15

    # Training (2-Stage Process)
    epochs_head: int = 1         # Stage 1: Frozen base
    epochs_finetune: int = 1     # Stage 2: Fine-tuning
    lr_head: float = 1e-3
    lr_finetune: float = 1e-5
    unfreeze_layers: int = 30
    patience: int = 3

    # Paths
    data_dir: Path = Path("data/PlantVillage")
    models_dir: Path = Path("models")
    reports_dir: Path = Path("reports")
    figures_dir: Path = Path("reports/figures")

    # Model filenames
    best_model_path: Path = Path("models/best_model.keras")
    final_model_path: Path = Path("models/final_model.keras")

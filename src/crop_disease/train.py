"""Training script: handles data loading, class weights, and 2-stage training."""
import argparse
from dataclasses import asdict
import hashlib
import json
import platform
import shutil
import subprocess
from pathlib import Path
import tensorflow as tf

from .config import Config
from .data import build_datasets
from .model import (
    build_frozen_model,
    compile_model,
    unfreeze_for_finetuning,
)
from .utils import set_seed, ensure_dirs, get_callbacks, get_class_weights


def train(cfg: Config, resume_head: Path | None = None, initial_epoch: int = 0) -> None:
    # 1. Setup
    set_seed(cfg.seed)
    ensure_dirs(cfg.models_dir, cfg.reports_dir, cfg.figures_dir)

    # 2. Data
    print("Loading datasets...")
    train_ds, val_ds, test_ds, class_names, train_labels = build_datasets(cfg)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True) if shutil.which("git") else None
    split_file = cfg.reports_dir / "grouped_split_manifest.json"
    provenance = {
        "config": asdict(cfg), "python": platform.python_version(),
        "tensorflow": tf.__version__, "keras": tf.keras.__version__,
        "git_revision": revision.stdout.strip() if revision and revision.returncode == 0 else None,
        "split_sha256": hashlib.sha256(split_file.read_bytes()).hexdigest(),
        "resume_sha256": hashlib.sha256(resume_head.read_bytes()).hexdigest() if resume_head else None,
        "initial_epoch": initial_epoch,
    }
    (cfg.models_dir / "run.json").write_text(json.dumps(provenance, indent=2, default=str))
    if resume_head:
        saved_names = (resume_head.parent / "class_names.txt").read_text(encoding="utf-8").splitlines()
        if saved_names != class_names:
            raise ValueError("Checkpoint class order differs from the training dataset")
    (cfg.models_dir / "class_names.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")

    # 3. Fix Class Imbalance
    print("Calculating class weights...")
    class_weights = get_class_weights(train_labels)

    head_path = cfg.models_dir / "best_head.keras"
    if resume_head:
        model = tf.keras.models.load_model(resume_head, compile=bool(initial_epoch))
        if not initial_epoch:
            compile_model(model, learning_rate=cfg.lr_head)
        baseline = model.evaluate(val_ds, return_dict=True, verbose=2)
        head_metrics = {"val_accuracy": [baseline["accuracy"]], "val_loss": [baseline["loss"]]}
        shutil.copyfile(resume_head, head_path)
        if initial_epoch:
            print(f"Restored optimizer step {int(model.optimizer.iterations.numpy())}")
            callbacks = get_callbacks(head_path, patience=cfg.patience)
            for callback in callbacks:
                if isinstance(callback, tf.keras.callbacks.ModelCheckpoint) and callback.save_best_only:
                    callback.best = baseline["accuracy"]
            history = model.fit(
                train_ds, validation_data=val_ds, initial_epoch=initial_epoch,
                epochs=cfg.epochs_head, class_weight=class_weights,
                callbacks=callbacks, shuffle=False, verbose=2,
            )
            for metric, values in history.history.items():
                head_metrics.setdefault(metric, []).extend(values)
            model.load_weights(head_path)
    else:
        # 4. Build Model
        print("Building model...")
        model = build_frozen_model(cfg)
        compile_model(model, learning_rate=cfg.lr_head)

        # 5. Stage 1: Train Frozen Base
        print("\n--- Stage 1: Training Frozen Base ---")
        callbacks_stage1 = get_callbacks(head_path, patience=cfg.patience)

        head_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=cfg.epochs_head,
            class_weight=class_weights,
            callbacks=callbacks_stage1,
            shuffle=False,
            verbose=2,
        )

        head_metrics = head_history.history
        model.load_weights(head_path)

    # 6. Stage 2: Fine-tuning
    print("\n--- Stage 2: Fine-tuning Top Layers ---")
    unfreeze_for_finetuning(model, cfg)
    compile_model(model, learning_rate=cfg.lr_finetune)

    fine_path = cfg.models_dir / "best_finetune.keras"
    callbacks_stage2 = get_callbacks(fine_path, patience=cfg.patience)

    fine_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.epochs_finetune,
        class_weight=class_weights,
        callbacks=callbacks_stage2,
        shuffle=False,
        verbose=2,
    )

    # 7. Save Final Model
    model.save(cfg.final_model_path)
    best = max(((head_path, head_metrics), (fine_path, fine_history.history)),
               key=lambda pair: max(pair[1]["val_accuracy"]))
    shutil.copyfile(best[0], cfg.best_model_path)
    summary = {"head": head_metrics, "resumed": bool(resume_head), "fine_tuning": fine_history.history,
               "selected_checkpoint": best[0].name}
    (cfg.models_dir / "history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Training complete. Final model saved to {cfg.final_model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Config.data_dir, help="Path to dataset")
    parser.add_argument("--output-dir", type=Path, default=Config.models_dir)
    parser.add_argument("--epochs-head", type=int, default=Config.epochs_head)
    parser.add_argument("--epochs-finetune", type=int, default=Config.epochs_finetune)
    parser.add_argument("--resume-head", type=Path, help="Start Stage 2 from a saved head checkpoint")
    parser.add_argument("--initial-epoch", type=int, default=0, help="Completed frozen-head epochs")
    args = parser.parse_args()
    if args.initial_epoch and (not args.resume_head or not 0 < args.initial_epoch < args.epochs_head):
        parser.error("Provide --resume-head and a completed epoch below --epochs-head")
    if args.resume_head and not args.resume_head.is_file():
        parser.error("The Stage 1 checkpoint does not exist")

    # Instantiate config (allowing CLI override for data_dir)
    if any(args.output_dir.glob("*.keras")):
        parser.error("Checkpoints already exist. Choose a new --output-dir to preserve them.")
    cfg = Config(data_dir=args.data_dir, models_dir=args.output_dir,
                 best_model_path=args.output_dir / "best_model.keras",
                 final_model_path=args.output_dir / "final_model.keras",
                 epochs_head=args.epochs_head, epochs_finetune=args.epochs_finetune)
    train(cfg, args.resume_head, args.initial_epoch)

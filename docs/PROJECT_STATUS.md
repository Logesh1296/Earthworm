# Earthworm project status

## Release status

The evaluated checkpoint, deployment bundle and frozen split are recorded in [the release inventory](release.json). Phases 5–8 added repository setup, a model card, portfolio material, a tested FastAPI inference path, release verification, CI configuration and a monitoring and rollback guide. The source is public on GitHub. Hosted deployment requires separate owner approval. Field accuracy and monitoring under real traffic remain unmeasured.

## Phases 1–4 · Training and held-out evaluation

The grouped run at batch size 16 reached the first stage and logged repeated GPU allocation failures. The process exited before a checkpoint. The retry used batch size 4, disables model-level XLA compilation and caps cuDNN workspace at 64 MiB. Both smoke stages request one epoch.

## Verified

- Ubuntu WSL2 exposes 5.8 GiB RAM and 4 GiB swap. Python 3.11.18 and TensorFlow 2.21.0 ran a convolution on the RTX 2050 with CPU fallback disabled. TensorFlow reported 1594 MB available on the device during training.
- The input pipeline streams RGB pixel values in the 0–255 range. The model scales pixels once internally. The pretrained backbone loaded, and fine-tuning selected its last 30 layers by name. Training generated the ordered class names used for inference.
- The inventory contains 20,638 images in 15 classes. The first path-only partition contained seven cross-partition byte-identical groups and 13 explicitly numbered late-blight leaves shared by training and test. That manifest is superseded.
- The approved grouped manifest contains 14,441 training, 3,108 validation and 3,089 test images. All classes occur in every partition. Grouping uses the upstream leaf map, class-qualified camera identifiers, explicit repeat-day names and SHA-256 equality. The upstream map identified 14,935 images. There are 9,338 groups after combining evidence. An independent pass found zero cross-partition matches on these identifiers or file hashes. Other repeated leaves may lack identifiers.
- The grouping source and checksum are pinned in the split implementation. [Upstream PlantVillage leaf map](https://github.com/spMohanty/PlantVillage-Dataset/blob/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/leaf-map.json)

## Smoke run history

Stage 1 completed 3,611 training steps at batch size 4. Its training accuracy was 0.7738 and loss was 0.7048. On 3,108 validation images accuracy was 0.8211 and loss was 0.5269. The head checkpoint passed ZIP integrity verification (9,868,039 bytes). During training the GPU reported 31% utilization and 866 MiB in use at one sample. WSL reported zero swap use at that sample.

At Stage 2 startup the log recorded failed device allocations down to 75.58 MiB, then WSL stopped. Windows also recorded service failures from insufficient paging space during the run. Its sole page file was 2,821 MB on C:. GPU allocation and Windows commit pressure both need monitoring. I stopped a one-image probe before execution after discovering the host failures. No training job is active.

Windows completed a full boot on December 9 at 20:57 IST. Both page files are active (3,712 MB on C: and 2,944 MB on D:). Windows reported about 9.7 GiB of free virtual memory before starting WSL. The retry disables cuDNN autotuning to reduce allocation pressure.

Initial evaluation and Grad-CAM use validation images. The 3,089-image test set is reserved for the selected full-training checkpoint.
## Reproduce

From the project root in WSL, run the following command. The wrapper selects the project virtual environment and its NVIDIA libraries. Running Python without these library paths in a fresh shell produced a CPU-only device list.

```bash
TF_CUDNN_USE_AUTOTUNE=0 bash scripts/wsl-python.sh -m src.crop_disease.train --resume-head models/best_head.keras --output-dir models/smoke-retry
```

The active partition is stored in `reports/grouped_split_manifest.json`. Preserve the manifest alongside model artifacts. Training uses the class order saved in `models/class_names.txt`.

## Completed smoke evaluation and explainability

The fresh GPU probe changed the final MobileNetV2 convolution weights. The resumed epoch completed 3,611 steps in 425 seconds with 85.52% validation accuracy and 0.4423 validation loss. All three output models reloaded with 15 outputs. The runtime logged an unresolved cuStreamGetGreenCtx symbol, then completed training and evaluation.

Independent inference on the 3,108 validation images scored 85.55% accuracy, 0.4422 loss and 0.8325 macro F1. This differs by one correct prediction from the in-training validation result. Tomato early blight had the lowest recall (72/151). The model classified 17 of those images as bacterial spot and 16 as Septoria leaf spot. See reports/validation for the metrics, confusion matrix and predictions.

The correct pepper bacterial spot overlay highlights the damaged upper-left edge and adjacent background. The missed case highlights the upper-right margin and background while the central spot receives little emphasis. Two examples cannot establish the frequency of background reliance.

## Full training

The frozen stage completed epochs 1–2 in models/full and resumed from the second epoch checkpoint for epochs 3–10 in models/full-resumed. The highest head validation accuracy was 89.61% at epoch 8. The fine-tuning stage completed all 10 epochs, selecting epoch 10 with 92.21% validation accuracy and 0.2397 validation loss. Training exited successfully. The selected best_model.keras matches best_finetune.keras by SHA-256 (BDC8C00CB8ADED68B22AFB390077F918CC160B997C8A88E34DBB0F3FAB2B5844).

The original and resumed CSV logs together cover all 20 completed epochs. Resuming restores model and optimizer state. The restart reset the input shuffle sequence and callback counters.

## Held-out results

The selected model classified 2,865 of 3,089 test images correctly (92.75% accuracy, loss 0.2343, macro F1 0.9183, weighted F1 0.9270). Prediction paths matched the frozen test manifest in order. Tomato early blight had the lowest recall at 70.47% (105/149). Reports are in reports/test.

## Release verification

The float32 LiteRT export passed the 45-image validation check. Changing the JPEG decoder reduced the largest HTTP score difference from 0.12762 to 0.0000103, with all 45 top labels matching Keras. Eight local training and serving tests passed. A separate serving environment passed five tests and skipped the three training-only checks. Docker Desktop built the Linux image and served a validation JPEG with the correct release digest. Both GitHub Actions jobs passed on the [initial public release run](https://github.com/Logesh1296/Earthworm/actions/runs/48974710834). [Operations and measured results](OPERATIONS.md)

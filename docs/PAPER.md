# Earthworm: Leaf-grouped evaluation and CPU deployment of a crop disease classifier

**Earthworm project · Technical research report · 12 December 2026**

## Abstract

Multiple photographs of the same leaf can cross an image-level train–test split and obscure what a classifier has learned to recognize. We studied this problem in 20,638 PlantVillage images covering 15 pepper, potato and tomato crop-health classes. We grouped identifiable leaves and duplicate files before partitioning the data, fine-tuned MobileNetV2 on a 4 GB laptop GPU, and reserved 3,089 images for the selected checkpoint. The classifier identified 2,865 test images correctly (92.75% accuracy, 0.9183 macro F1). Recall varied from 70.47% for tomato early blight to 100% for several classes. A float32 LiteRT export reduced median warm CPU inference time from 64.01 to 10.99 ms on the same laptop. Testing the full HTTP path exposed a JPEG decoding discrepancy that testing the exported model alone had missed. These results characterize one grouped split and one deployment platform.

## 1. Introduction

PlantVillage provides labeled examples for studying image-based disease recognition [1]. Here the prediction target is a crop–condition pair assigned to a photograph. Two engineering questions motivated this study. First, how accurately does a compact pretrained classifier distinguish these classes when identifiable photographs of the same leaf stay together? Second, does an application receiving the original image bytes reproduce the selected model's decisions and scores?

## 2. Materials and methods

### 2.1 Dataset and partitioning

We used the 15-class PlantVillage subset distributed by emmarex [2]. A path-based partition assigned seven groups of byte-identical files to multiple partitions. Thirteen explicitly numbered late-blight leaves also occurred in both training and test. We discarded that partition before model selection.

The revised procedure joined files linked by the pinned PlantVillage leaf map, class-qualified camera identifiers, explicit repeat-day names or identical SHA-256 hashes. The leaf map covered 14,935 images. Combining the available evidence yielded 9,338 groups. A seeded split assigned whole groups to training (14,441 images), validation (3,108) and test (3,089). Every class appeared in each partition. An independent audit found zero shared identifiers or byte hashes across partitions. Leaves without matching identifiers may still recur. [Split implementation](../src/crop_disease/splits.py)

### 2.2 Training and checkpoint selection

We resized RGB input to 224 × 224 pixels. The model applied training-time flips, rotation, zoom and contrast variation, followed by MobileNetV2 input scaling. An ImageNet-initialized MobileNetV2 backbone [3] fed a global average pooling layer and a 15-class softmax head. Training used class weights, Adam and sparse categorical cross-entropy. The head trained for ten epochs at a learning rate of 0.001. Fine-tuning enabled updates to the last 30 backbone layers for ten epochs at 0.00001. We selected checkpoints by validation accuracy.

The grouped run at batch size 16 failed before saving a checkpoint. Streaming batches of four, disabling model-level XLA compilation and limiting cuDNN workspace made the frozen-stage smoke run feasible. The first fine-tuning attempt encountered allocation failures and WSL stopped while Windows recorded paging-space errors. After increasing paging capacity and disabling cuDNN autotuning, a resumed smoke run completed. The full run also recovered from an interruption after frozen-stage epoch two. The checkpoint restored model and optimizer state; the input shuffle sequence and callback counters restarted. [Run history](PROJECT_STATUS.md)

### 2.3 Evaluation and deployment protocol

We used validation images for the smoke evaluation and Grad-CAM inspection [4]. After full training and checkpoint selection, we evaluated the selected Keras model on the reserved test partition. We report image-level accuracy, cross-entropy, per-class recall and F1. Macro F1 weights the 15 classes equally, while weighted F1 weights classes by test support.

For deployment we selected three validation images per class. The export check required the same top prediction on all 45 and a maximum absolute score difference of 0.01 on identical input tensors. A separate loopback HTTP check sent the original image bytes and compared each of the three returned scores with the Keras reference. Warm model timings used batch size one and two CPU threads. The HTTP timings include decoding, resizing, inference, serialization and local transport. [Benchmark procedure](OPERATIONS.md)

## 3. Results

**Table 1. Validation during development and final held-out performance.** The smoke and full-run rows describe different checkpoints.

| Checkpoint and partition | Images | Accuracy | Cross-entropy | Macro F1 |
|---|---:|---:|---:|---:|
| Smoke fine-tune, independent validation | 3,108 | 85.55% | 0.4422 | 0.8325 |
| Full fine-tune, selected epoch 10, validation | 3,108 | 92.21% | 0.2397 | — |
| Selected checkpoint, held-out test | 3,089 | 92.75% | 0.2343 | 0.9183 |

The held-out evaluation produced 224 errors and a weighted F1 of 0.9270. Tomato early blight had the lowest recall (105/149) despite precision of 92.11%. The largest individual confusion involved 16 tomato spider-mite images classified as target spot. Across classes, 52 diseased images received a healthy label. Healthy potato achieved 24/24 recall, but its precision was 72.73%. These examples show why aggregate accuracy alone gives an incomplete account of the classifier. [Per-class results](../reports/test/classification_report.txt)

![Confusion matrix for the selected checkpoint on the grouped test partition](../reports/test/confusion_matrix.png)

*Figure 1. Held-out confusion matrix. Rows are reference classes and columns are predictions. The underlying counts are available as [CSV](../reports/test/confusion_matrix.csv).*

**Table 2. Warm inference on the WSL laptop CPU.** Artifact sizes describe the saved files. The Keras training archive can include optimizer state.

| Artifact | Size (MB, decimal) | Median (ms) | 95th percentile (ms) |
|---|---:|---:|---:|
| Keras reference | 22.10 | 64.01 | 89.53 |
| Float32 LiteRT | 8.96 | 10.99 | 15.43 |

The float16 candidate exceeded the score tolerance (0.01160). Float32 matched all 45 top labels with a maximum score difference of 0.00000966 on identical tensors. The initial HTTP service also matched all 45 labels, yet one score differed by 0.12762. Matching the JPEG decoding settings to the reference reduced the maximum reported score difference to 0.0000103. Median end-to-end request latency was 19.01 ms and the 95th percentile was 36.41 ms. [Export measurements](../reports/deployment/benchmark.json) · [HTTP measurements](../reports/deployment/http.json)

## 4. Discussion and limitations

The grouped split addresses a documented source of leakage. We did not train an otherwise identical model on the discarded split, so the effect of grouping on accuracy cannot be quantified here. Performance estimates come from one training run and one split. Multiple images within a leaf group can remain correlated, and the class-level estimates have very different sample sizes.

Two smoke-model Grad-CAM examples offer a hypothesis for further study. A correctly classified pepper image emphasized a damaged edge and nearby background. A missed case emphasized a margin while giving little weight to a central spot. Two selected images cannot establish how often the model relies on background cues. Testing on independently collected field photographs, with group identifiers and expert labels, would address a different question from performance on PlantVillage.

For deployment, the score discrepancy first appeared when the input changed from a prepared tensor to an encoded file. Checking top-label agreement alone would have accepted the original decoder. The revised service met both criteria on the validation sample. Its latency measurements describe sequential requests on one CPU, and its 45-image parity check provides limited coverage of real camera encodings and operating conditions.

## 5. Conclusion

A leaf-grouped evaluation yielded 92.75% held-out accuracy for 15 crop-health classes. Tomato early blight accounted for 44 missed cases among 149 examples. The float32 CPU service retained the reference model's top prediction on the 45-image deployment sample. The split audit and the JPEG comparison each exposed a failure that an aggregate accuracy figure would have concealed.

## Reproducibility and availability

The repository includes the original notebook, training and evaluation code, pinned WSL dependencies, aggregate results and synthetic regression tests. The release inventory records the evaluated dataset, split and model checksums. The local illustrated engineering record preserves the experiment chronology. Setup, artifact requirements and reproduction commands appear in the [README](../README.md), [release inventory](release.json) and [operations guide](OPERATIONS.md).

## References

1. Mohanty SP, Hughes DP, Salathé M. Using Deep Learning for Image-Based Plant Disease Detection. *Frontiers in Plant Science*. 2016. [Article](https://doi.org/10.3389/fpls.2016.01419)
2. emmarex. PlantVillage Dataset, 15-class distribution. [Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) · [Upstream leaf map at the revision used](https://github.com/spMohanty/PlantVillage-Dataset/blob/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/leaf-map.json)
3. Sandler M, Howard A, Zhu M, Zhmoginov A, Chen LC. MobileNetV2: Inverted Residuals and Linear Bottlenecks. *CVPR*. 2018. [Paper](https://arxiv.org/abs/1801.04381)
4. Selvaraju RR et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *ICCV*. 2017. [Paper](https://arxiv.org/abs/1610.02391)

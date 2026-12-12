# Earthworm model card

Version 1.0 uses ImageNet-initialized MobileNetV2 with global average pooling and a 15-way softmax. It accepts a single RGB image resized to 224 × 224, with raw pixel values in [0,255]. The model performs scaling. The intended use is a technical demonstration of supervised leaf-image classification.

## Evidence

Training used 14,441 images, validation used 3,108 and the final held-out evaluation used 3,089. Leaf grouping used upstream metadata, camera identifiers and exact content hashes. All known groups were confined to one partition. Unknown related leaves may still exist. Seed 42 and the release manifest identify the evaluated split.

The classifier achieved 92.75% test accuracy, 0.2343 test loss, 0.9183 macro F1 and 0.9270 weighted F1. Tomato early blight recall was 70.47%. There were 52 diseased test images assigned a healthy class. Healthy potato had only 24 test images. Use the per-class supports when interpreting those scores. [Results](../reports/test/classification_report.txt)

## Intended input and limitations

Inputs should show one pepper, potato or tomato leaf comparable to the PlantVillage collection. The classifier always scores its 15 supported labels. Field imagery, other crops, mixed symptoms, probability calibration and treatment decisions have no validation here. A softmax score represents model preference among the supported labels.

## Provenance and rights

The local subset came from [emmarex/plantdisease](https://www.kaggle.com/datasets/emmarex/plantdisease). The original PlantVillage collection and leaf grouping are associated with Mohanty, Hughes and Salathé. See the [original repository](https://github.com/spMohanty/PlantVillage-Dataset) and [2016 paper](https://doi.org/10.3389/fpls.2016.01419). MobilenetV2 follows [Sandler et al.](https://doi.org/10.1109/CVPR.2018.00474). The MIT license covers original Earthworm code. Refer to the upstream terms for dataset images, pretrained weights and any redistribution of derived model artifacts.

The release inventory records the selected checkpoint, class order, grouped split and dataset digest. [Release inventory](release.json)

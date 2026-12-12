# Earthworm · Crop disease classification

## GitHub description

MobileNetV2 classifier for 15 PlantVillage crop-health classes, with leaf-grouped evaluation, GPU checkpoint recovery and Grad-CAM. Held-out accuracy reached 92.75%.

## Resume bullets

- Built a TensorFlow pipeline for 20,638 pepper, potato and tomato images. Combined physical-leaf metadata, camera identifiers and SHA-256 hashes to keep related samples together across training, validation and test.
- Trained and fine-tuned ImageNet-pretrained MobileNetV2 on a 4 GB RTX 2050, recovering an interrupted run from the saved model and Adam optimizer state. Classified 2,865 of 3,089 held-out images correctly across 15 classes, with 91.83% macro F1.

## Interview example

The float32 LiteRT deployment reduced the model artifact from 22.10 MB to 8.96 MB and median warm CPU inference from 64.01 ms to 10.99 ms. The Keras and LiteRT models agreed on the top label for all 45 validation images in the export check. [Benchmark](../reports/deployment/benchmark.json)

A file-level split looked clean because every path was unique. A content audit found seven byte-identical groups spanning partitions. Filename evidence also linked repeated photographs of the same leaf. The revised split preserved these groups and reserved the test partition until after checkpoint selection. Tomato early blight remained the weakest class by recall at 105 of 149 test cases. Field performance remains unmeasured.

[Per-class results](../reports/test/classification_report.txt) · [Engineering status](PROJECT_STATUS.md)

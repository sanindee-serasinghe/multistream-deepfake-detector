# Multimodal Deepfake Detection via Spatial, Temporal, and Background Consistency Modelling

A PyTorch detector for video deepfakes on the DeepFakeDetection (DFD) dataset.
Three image-classifier streams — spatial, temporal, and background — score each
video, and video-level late fusion combines them with weights tuned on the
validation set.

**Status:** work in progress: code being cleaned up and published in stages.

## Overview

This repository will hold Sanindee Serasinghe's final-year BSc project
(APIIT / Staffordshire University, 2026). The code is Python, developed in
Google Colab, and will be published in stages: the source first, then links
to the weights. The three weight files will be hosted on Hugging Face. The
dataset is never committed.

## How it works

Each stream turns a video into images and runs an image classifier:

| Stream | Input | Classifier |
| --- | --- | --- |
| Spatial | MediaPipe face crops | EfficientNet-B0 |
| Temporal | Optical-flow magnitude images | ResNet-18 |
| Background | Face masked out; the surrounding region | ResNet-18 |

Video-level late fusion then combines the three streams. The fusion weights
are tuned on the validation set.

```mermaid
flowchart LR
  video[Video] --> spatial["Spatial: EfficientNet-B0"]
  video --> temporal["Temporal: ResNet-18"]
  video --> background["Background: ResNet-18"]
  spatial --> fusion[Late fusion]
  temporal --> fusion
  background --> fusion
  fusion --> decision[Video-level decision]
```

## Results

On the test set the fused detector reaches 96.67% video-level accuracy
(58/60 test videos), with F1 0.967 and ROC-AUC 0.962.

| Measure | Result |
| --- | --- |
| Video-level test accuracy | 96.67% (58/60) |
| F1 | 0.967 |
| ROC-AUC | 0.962 |
| Spatial stream alone | 86% frame-level |
| Temporal stream alone | ~51% |
| Background stream alone | ~52% |

The test set is small (60 videos, 95% confidence interval roughly 89–99%).
On their own, the temporal and background streams are near chance. Most of
the gain appears to come from per-video aggregation of the spatial model.

## Dataset

Experiments use the DeepFakeDetection (DFD) dataset. It is not redistributed
with this project and is never committed to the repository.

## Project structure

TODO. The directory layout will be documented when the code is published.

## Getting started

TODO. Install and run instructions will be added with the code.

## Responsible use

This detector can be evaded. Do not rely on it alone for high-stakes decisions.

## Citation

```bibtex
@misc{serasinghe2026multimodal,
  author       = {Serasinghe, Sanindee},
  title        = {{Multimodal Deepfake Detection via Spatial, Temporal, and Background Consistency Modelling}},
  year         = {2026},
  howpublished = {BSc thesis, APIIT / Staffordshire University}
}
```

## Licence

Released under the [MIT Licence](LICENSE). Copyright 2026 Sanindee Serasinghe.

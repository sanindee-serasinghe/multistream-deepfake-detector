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

The rates below are copied from the original Colab run. This repository
does not recompute them, and the dataset and the weights are not included.
The full table, the confidence interval, and the caveats are in
[docs/results.md](docs/results.md) and
[docs/limitations.md](docs/limitations.md). The same numbers are in
[results/metrics.json](results/metrics.json).

96.7% video-level accuracy (58/60) on a 60-video held-out DFD test subset.

That test result is accuracy 0.9667, F1 0.9667, and ROC-AUC 0.9622.
The 95% Wilson confidence interval for 58/60 is 88.6% to 99.1% (0.8864 to 0.9908).

| Measure | Result |
| --- | --- |
| Video-level test accuracy | 0.9667 (58/60) |
| F1 | 0.9667 |
| ROC-AUC | 0.9622 |
| 95% Wilson interval | 88.6% to 99.1% (0.8864 to 0.9908) |
| Spatial stream, frame-level test | accuracy 0.8610, ROC-AUC 0.9258 (1978 frames) |
| Temporal stream, frame-level test | accuracy 0.5122 (1974 frames) |
| Temporal stream, video-level test | accuracy 0.5167 (60 videos) |
| Background stream, frame-level test | accuracy 0.5157 (1978 frames) |

The temporal and background streams are near chance on their own. Most of
the gain comes from averaging the spatial model over the frames of each
video. The reported weights, chosen by validation F1 in the Colab
video-temporal fusion, are spatial 0.20, temporal 0.80, and background
0.00. `dfdetect fuse` is the three-stream mean fusion, which scored the
same test accuracy 0.9667 with weights 0.80 / 0.00 / 0.20. Details and the
streams' validation numbers are in the results note.

## Dataset

Experiments use the DeepFakeDetection (DFD) dataset. It is not redistributed
with this project and is never committed to the repository.

## Usage

Python 3.11 or newer. The DeepFakeDetection dataset is not included. Obtain
it yourself and point the commands at those videos. Nothing below downloads
the dataset or the trained weights.

```bash
python -m pip install -e ".[extract]"
```

On Debian or Ubuntu, install `libegl1` and `libgles2` before face or ring
extraction. MediaPipe 1.x links those libraries. Optical-flow extraction
does not need them.

```bash
export DFD_REAL_DIR=./raw/DFD_original_sequences
export DFD_FAKE_DIR=./raw/DFD_manipulated_sequences/DFD_manipulated_sequences

dfdetect extract faces
dfdetect extract rings
dfdetect extract flow

dfdetect train spatial
dfdetect train temporal
dfdetect train ring

dfdetect eval spatial
dfdetect eval temporal
dfdetect eval ring

dfdetect fuse
```

Each command accepts `--config` (default `configs/default.yaml` when that
file is in the working directory) and `--help`. Settings load in this
order: built-in defaults (the evaluated run: seed 42, 5 epochs, 1 fps, 200
videos per class, 224 crops), the YAML file, environment variables
(`DFD_DATA_ROOT`, `DFD_MODELS_DIR`, `DFD_OUTPUT_ROOT`, `DFD_EPOCHS`, and the
other `DFD_*` paths in `legacy/.env.example`), then CLI flags.
`--no-pretrained` skips the ImageNet weight download. Training otherwise
starts from ImageNet, which is what the evaluated run did.

`dfdetect fuse` is video-level late fusion of the three streams. Each
video score is the mean of that stream's frame probabilities. The weights
are a 0.1 grid chosen by validation F1, which is what
`legacy/src/eval_fusion_triple.py` does. Two older fusion scripts are not
commands: `eval_fusion_late.py` (spatial and temporal only) and
`eval_fusion_triple_video_temporal.py` (temporal scores from a second
classifier, which the legacy notes call the final Colab script). Frame-level
metrics for one stream stay on `dfdetect eval`.

Videos must sit directly in the real directory and the fake directory, not
in subfolders. That is the same listing the legacy extractors used.

## Project structure

```text
src/dfdetect/          installable package (the dfdetect command)
  cli.py               extract, train, eval, fuse
  config.py            defaults, YAML, environment, CLI overrides
  data/                split, transforms, one image dataset, extraction
  models/              EfficientNet-B0, ResNet-18, checkpoint loading
  train/loop.py        one train/validate loop for all three streams
  eval/                metrics, plots, video means, triple fusion
configs/default.yaml   evaluated-run settings
legacy/                original scripts, kept as the historical record
```

`legacy/src/` is not the interface to extend. `legacy/README.md` maps each
script to the command that replaces it.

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

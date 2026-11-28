# Baseline Scope Spec — FYP Deepfake Detection (DFD, No Audio)

> **Environment:** Google Colab GPU | PyTorch | DFD dataset (original vs manipulated)
> **Classification task:** Binary — Real vs Fake (face-crop images from video)

---

## 0. Project Goal

- [ ] Build a **reproducible** deepfake detection baseline
- [ ] Classify videos as **Real** vs **Fake** using face-crop images from DFD
- [ ] Produce evaluation metrics and plots suitable for thesis Testing chapter

---

## 1. Dataset Scope

| Item | Detail |
|------|--------|
| **Dataset** | Deep Fake Detection (DFD) — original vs manipulated videos |
| **Labels** | `real` = original sequences, `fake` = manipulated sequences |
| **Audio** | Not used (out-of-scope for baseline) |
| **Subset policy** | Representative subset allowed (up to N videos per class) |

---

## 2. Inputs / Outputs

### Inputs

- [ ] `REAL_DIR` — directory of original (real) videos
- [ ] `FAKE_DIR` — directory of manipulated (fake) videos

### Outputs

- [ ] **Face-crop dataset on disk:**

```
OUT_DATA_DIR/
  train/real/faces/
  train/fake/faces/
  val/real/faces/
  val/fake/faces/
  test/real/faces/
  test/fake/faces/
```

- [ ] **Trained model checkpoint:** `models/baseline_best.pt`
- [ ] **Evaluation artifacts:**
  - `outputs/confusion_matrix.png`
  - `outputs/roc_curve.png`
  - `outputs/metrics.json` *(recommended)*

---

## 3. Dataset Split Policy (MUST Be by Video)

- [ ] Split ratio: **70 / 15 / 15** (train / val / test)
- [ ] Split at the **video level** — all frames from one video go to the same split only
- [ ] Use fixed random seed: **SEED = 42**
- [ ] Verify: no video ID appears in more than one split (prevents data leakage)

---

## 4. Preprocessing Pipeline

**Goal:** Convert videos to 224x224 face-crop JPEGs.

### Frame Sampling

- [ ] Sample frames at **1 FPS** from each video (configurable)

### Face Detection

- [ ] Use **MediaPipe Face Detection** (fallback: OpenCV Haar/DNN if needed)
- [ ] For each sampled frame:
  - [ ] Detect face bounding box
  - [ ] Crop face region
  - [ ] Resize to **224 x 224**
  - [ ] Save as `.jpg` in `{split}/{class}/faces/`

### Quality Handling

- [ ] No face detected in frame → **skip frame**
- [ ] Video yields too few face frames → **log warning**, optionally skip video
- [ ] **Log counts** at end of preprocessing:
  - Videos processed (per class, per split)
  - Frames saved
  - Frames skipped (no face)
  - Corrupt / unreadable videos

---

## 5. Model Choice

| Item | Detail |
|------|--------|
| **Backbone** | EfficientNet-B0 (ImageNet-pretrained) via `timm` |
| **Head** | Replace classifier with **1-logit output** (binary) |
| **Rationale** | Fast, widely used, good accuracy/compute tradeoff, Colab-friendly |

---

## 6. Training Plan

### Data Loading

- [ ] Load face-crop images from `train/` and `val/` splits only

### Transforms

- [ ] **Train:** `RandomResizedCrop(224)` → `RandomHorizontalFlip` → `Normalize(ImageNet)`
- [ ] **Val/Test:** `Resize(256)` → `CenterCrop(224)` → `Normalize(ImageNet)`

### Training Config

| Item | Detail |
|------|--------|
| **Loss** | `BCEWithLogitsLoss` (binary) |
| **Optimizer** | AdamW, LR = **1e-4** (configurable) |
| **Epochs** | 5–10 initially |
| **Hardware** | GPU (`cuda`) if available, fallback CPU |

### Per-Epoch Tracking

- [ ] Train loss, train accuracy
- [ ] Val loss, val accuracy, **val F1**
- [ ] Save best checkpoint by **val F1** → `models/baseline_best.pt`

---

## 7. Evaluation (Test Split Only)

- [ ] Load best checkpoint `models/baseline_best.pt`
- [ ] Evaluate on **test split face crops only**

### Metrics to Compute

- [ ] Confusion Matrix
- [ ] Accuracy
- [ ] Precision
- [ ] Recall
- [ ] F1-score
- [ ] ROC-AUC + ROC curve

### Artifacts to Save

- [ ] `outputs/confusion_matrix.png`
- [ ] `outputs/roc_curve.png`
- [ ] `outputs/metrics.json` — all metrics in one file
- [ ] Print metrics summary to console

---

## 8. Definition of "Baseline Complete"

Baseline is **done** when you can run these three steps end-to-end without manual intervention:

1. [ ] **Preprocessing script** → generates `OUT_DATA_DIR/` with `train/val/test` splits
2. [ ] **Training script** → produces `models/baseline_best.pt`
3. [ ] **Evaluation script** → produces metrics + plots in `outputs/`
4. [ ] Metrics are **stable and reportable** in thesis (even if not SOTA)

---

## 9. Explicitly Out-of-Scope (Do NOT Implement Yet)

These are deferred until after baseline is validated:

- Temporal modeling (LSTM / 3D CNN / sequence models)
- Background inconsistency features (optical flow, flicker metrics)
- GRID dataset and audio-visual sync modeling
- Multimodal fusion (attention / transformers)
- FastAPI + Docker deployment
- ONNX / TorchScript optimization

---

## Quick-Reference: Execution Order

```
Step 1  →  preprocess.py   →  Videos → face crops in OUT_DATA_DIR/
Step 2  →  train.py        →  Face crops → models/baseline_best.pt
Step 3  →  evaluate.py     →  Test crops + checkpoint → outputs/
```

## Key Config Constants

```python
SEED          = 42
FPS_SAMPLE    = 1
IMG_SIZE      = 224
SPLIT_RATIO   = (0.70, 0.15, 0.15)   # train / val / test
BACKBONE      = "efficientnet_b0"
LR            = 1e-4
EPOCHS        = 10
BATCH_SIZE    = 32
```

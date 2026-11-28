# Legacy code

This folder is the original code as submitted for the BSc thesis at APIIT / Staffordshire University (2026). It was developed in Google Colab. It is kept for reference and reproducibility. Paths and checkpoint loading are updated in place. The file layout is unchanged. Later pull requests fix the issues that are still open below.

The private Colab notebook address that headed `fyp_final.py` has been removed. `demo/.vscode/launch.json` was an editor file and is not included. There are no model weights, no dataset, and no run outputs.

## Scripts

| Path | Role |
| --- | --- |
| `src/config.py` | Shared paths, seed, and training settings. |
| `src/face_detector.py` | Shared BlazeFace detector and the face-crop and ring maths. |
| `src/checkpoint.py` | Load a checkpoint with `weights_only=True`. |
| `.env.example` | Environment variables for paths and `DFD_EPOCHS`. No secrets. |
| `src/extract_faces.py` | Extract. Face crops for the spatial stream. |
| `src/extract_temporal.py` | Extract. Optical-flow magnitude images for the temporal stream. |
| `src/extract_bg_ring.py` | Extract. Background-ring images with the face masked out. |
| `src/train_baseline.py` | Train. EfficientNet-B0 on the face crops. |
| `src/train_temporal.py` | Train. ResNet-18 on the flow images. |
| `src/train_bg_ring.py` | Train. ResNet-18 on the background rings. |
| `src/eval_baseline.py` | Eval. Spatial model, frame level. |
| `src/eval_temporal.py` | Eval. Temporal model, frame level. |
| `src/eval_temporal_video_level.py` | Eval. Temporal scores aggregated per video. |
| `src/eval_bg_ring.py` | Eval. Background-ring model. |
| `src/eval_fusion_late.py` | Fusion. Spatial and temporal scores. |
| `src/eval_fusion_triple.py` | Fusion. All three streams, with frame-level temporal scores. |
| `src/eval_fusion_triple_video_temporal.py` | Fusion. All three streams, with video-level temporal scores. This is the final evaluation script. |
| `demo/app.py` | Demo. Streamlit app for an uploaded video. |
| `demo/requirements.txt` | Packages the demo imports. |
| `requirements-extract.txt` | Pinned packages for face and background-ring extraction. |
| `demo/models/.gitkeep` | Placeholder. Weight files are not in this repository. |
| `fyp_final.py` | Colab notebook export. A record of the original session, and a duplicate of `src/`. |
| `BASELINE_SCOPE_SPEC.md` | Early scope notes for the baseline. |

## Face and background-ring extraction

Python 3.11 or newer. The Colab run pinned `mediapipe==0.10.14` and called `mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)`. That release has no wheel for Python 3.13, and MediaPipe 1.x removed `mp.solutions`. Extraction now uses the Tasks `FaceDetector` in `src/face_detector.py`.

`model_selection=1` is the full-range BlazeFace model (faces out to about 5 m). Short-range is `model_selection=0`. The Tasks model is Google's full-range file, float16 version 1:

`https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_full_range/float16/1/blaze_face_full_range.tflite`

SHA-256 `3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b`. The URL is pinned. The first run downloads it and checks the hash. The file is cached at `~/.cache/multistream-deepfake-detector/` and is not committed. `DFD_FACE_MODEL` can point at a local copy; that copy is checked against the same hash.

This file is not the `.tflite` that shipped inside mediapipe 0.10.14. The Tasks runtime will not load that older file. Boxes can differ from the Colab crops. The crop maths after the box does not: a face crop is 224x224, and a background ring is 1.6 times the longer face side with the face box scaled by 1.05 and painted black.

The Tasks API returns integer pixel boxes (`origin_x`, `origin_y`, `width`, `height`). The old API returned fractions of the frame. Pixel boxes are not converted back to fractions, because `int((x / width) * width)` is not always `x`. The face crop still clamps a negative origin and then adds the width, which is what `extract_faces` did. The ring still uses its own clip. On a relative box the ring's far edge is `int((xmin + width) * frame_width)`, which can be one pixel past `int(xmin * frame_width) + int(width * frame_width)`. A Tasks box has already dropped that fraction, so its ring edge is `origin + size`.

On Debian or Ubuntu, install `libegl1` before importing MediaPipe 1.x. The wheel links `libEGL.so.1`.

From the directory that should hold `raw/` and `data/` (paths are relative to the working directory; see `.env.example`):

```bash
python -m pip install -r legacy/requirements-extract.txt
# or: python -m pip install -e ".[extract]"
python legacy/src/extract_faces.py
python legacy/src/extract_bg_ring.py
```

## Known issues

- Paths in `src/config.py` used to be Google Colab paths (`/content/...` and `MyDrive/...`). They now come from environment variables, with relative defaults. See `.env.example`. Fixed.
- `EPOCHS` used to be 10. It is 5, which matches the run behind the reported results, and `DFD_EPOCHS` overrides it. Fixed.
- Checkpoints used to be loaded with `torch.load` and no `weights_only`. They now go through `src/checkpoint.py` (`weights_only=True` and `map_location`). The demo loads weights with `strict=True` and deletes its temporary upload. Fixed.
- Face extraction used to call `mediapipe.solutions`, which current MediaPipe does not provide. Both extractors now use `src/face_detector.py`. Fixed, with the model caveat in the extraction section above.
- Background-ring extraction still stops when each of `train`, `val`, and `test` already has more than 100 JPEGs, unless `FORCE_REEXTRACT_BG` is set in `src/config.py`. It prints that message. On a run that does continue, an existing ring JPEG is left as it is and is not counted. Face extraction overwrites JPEGs that are already there. Those guards are unchanged.
- `demo/app.py` preprocesses video differently from the pipeline that was evaluated.
- `fyp_final.py` is a notebook export. It contains shell lines such as `!nvidia-smi`, so it does not compile as Python, and it duplicates `src/`. Treat the scripts under `src/` as the source. It still contains the original Colab paths; it is a record of the session, not the program to run.

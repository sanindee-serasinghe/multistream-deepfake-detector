# Legacy code

This folder is the original code as submitted for the BSc thesis at APIIT / Staffordshire University (2026). It was developed in Google Colab. It is kept for reference and reproducibility. Later pull requests fix the issues below. This copy is the submitted snapshot.

The private Colab notebook address that headed `fyp_final.py` has been removed. `demo/.vscode/launch.json` was an editor file and is not included. There are no model weights, no dataset, and no run outputs.

## Scripts

| Path | Role |
| --- | --- |
| `src/config.py` | Shared paths, seed, and training settings. |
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
| `demo/models/.gitkeep` | Placeholder. Weight files are not in this repository. |
| `fyp_final.py` | Colab notebook export. A record of the original session, and a duplicate of `src/`. |
| `BASELINE_SCOPE_SPEC.md` | Early scope notes for the baseline. |

## Known issues

- `src/config.py` uses Google Colab paths. The scripts stay tied to that environment until those paths change.
- `EPOCHS` is 10 in `src/config.py`. The final run used 5.
- Checkpoints are loaded with `torch.load` and no `weights_only`.
- Face extraction calls `mediapipe.solutions`. That API has been removed in current MediaPipe.
- `demo/app.py` preprocesses video differently from the pipeline that was evaluated.
- `fyp_final.py` is a notebook export. It contains shell lines such as `!nvidia-smi`, so it does not compile as Python, and it duplicates `src/`. Treat the scripts under `src/` as the source.

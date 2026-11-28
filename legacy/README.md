# Legacy code

This folder is the original code as submitted for the BSc thesis at APIIT / Staffordshire University (2026). It was developed in Google Colab. It is kept for reference and reproducibility. Paths and checkpoint loading are updated in place. The file layout is unchanged. Later pull requests fix the issues that are still open below.

The private Colab notebook address that headed `fyp_final.py` has been removed. `demo/.vscode/launch.json` was an editor file and is not included. There are no model weights, no dataset, and no run outputs.

## Scripts

| Path | Role |
| --- | --- |
| `src/config.py` | Shared paths, seed, and training settings. |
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
| `demo/models/.gitkeep` | Placeholder. Weight files are not in this repository. |
| `fyp_final.py` | Colab notebook export. A record of the original session, and a duplicate of `src/`. |
| `BASELINE_SCOPE_SPEC.md` | Early scope notes for the baseline. |

## Known issues

- Paths in `src/config.py` used to be Google Colab paths (`/content/...` and `MyDrive/...`). They now come from environment variables, with relative defaults. See `.env.example`. Fixed.
- `EPOCHS` used to be 10. It is 5, which matches the run behind the reported results, and `DFD_EPOCHS` overrides it. Fixed.
- Checkpoints used to be loaded with `torch.load` and no `weights_only`. They now go through `src/checkpoint.py` (`weights_only=True` and `map_location`). The demo loads weights with `strict=True` and deletes its temporary upload. Fixed.
- Face extraction calls `mediapipe.solutions`. That API has been removed in current MediaPipe.
- `demo/app.py` preprocesses video differently from the pipeline that was evaluated.
- `fyp_final.py` is a notebook export. It contains shell lines such as `!nvidia-smi`, so it does not compile as Python, and it duplicates `src/`. Treat the scripts under `src/` as the source. It still contains the original Colab paths; it is a record of the session, not the program to run.

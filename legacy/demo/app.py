import hashlib
import sys
import tempfile
from pathlib import Path

# src/ is imported as top-level modules, the same way the train and eval scripts run.
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import cv2
import numpy as np
import streamlit as st
import timm
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from checkpoint import load_checkpoint
from config import MODELS_DIR


IMG_SIZE = 224
THRESHOLD = 0.5
FACE_CONF_HIGH = 0.65
FACE_CONF_LOW = 0.35
MAX_FRAMES = 60
FPS_SAMPLE = 1

SPATIAL_CKPT = MODELS_DIR / "baseline_best.pt"
BG_CKPT = MODELS_DIR / "bg_ring_best.pt"
TEMPORAL_CKPT = MODELS_DIR / "temporal_best.pt"

W_FACE = 0.8
W_BG = 0.2
W_TEMPORAL_BORDERLINE = 0.1

BG_RING_SCALE = 1.6
BG_FACE_MASK_SCALE = 1.05


def get_preprocess() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def _extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    # DataParallel checkpoints prefix every key. Strip that, then load strictly.
    if isinstance(state_dict, dict) and any(str(key).startswith("module.") for key in state_dict):
        state_dict = {str(key).removeprefix("module."): value for key, value in state_dict.items()}
    return state_dict


@st.cache_resource
def load_spatial_model(device_name: str) -> nn.Module:
    device = torch.device(device_name)
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
    state_dict = _extract_state_dict(load_checkpoint(SPATIAL_CKPT, device))
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


@st.cache_resource
def load_bg_model(device_name: str) -> nn.Module:
    device = torch.device(device_name)
    try:
        model = models.resnet18(weights=None)
    except TypeError:
        model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 1)
    state_dict = _extract_state_dict(load_checkpoint(BG_CKPT, device))
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


@st.cache_resource
def load_temporal_model(device_name: str) -> nn.Module:
    device = torch.device(device_name)
    state = load_checkpoint(TEMPORAL_CKPT, device)
    try:
        model = models.resnet18(weights=None)
    except TypeError:
        model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 1)
    state_dict = _extract_state_dict(state)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def infer_pil_image(model: nn.Module, device: torch.device, image: Image.Image, preprocess) -> float:
    x = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        logit = model(x).squeeze(1)
        prob = torch.sigmoid(logit).item()
    return float(prob)


def safe_clip_rect(x1, y1, x2, y2, w, h):
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(1, min(x2, w))
    y2 = max(1, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def detect_face_bbox(frame_rgb: np.ndarray, face_cascade):
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    if len(faces) == 0:
        return None

    h, w = frame_rgb.shape[:2]
    # Use the largest detected face when multiple faces exist.
    x, y, fw, fh = max(faces, key=lambda f: int(f[2]) * int(f[3]))
    return safe_clip_rect(int(x), int(y), int(x + fw), int(y + fh), w, h)


def crop_face(frame_rgb: np.ndarray, bbox):
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    crop = frame_rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return Image.fromarray(crop)


def crop_bg_ring(frame_rgb: np.ndarray, bbox):
    if bbox is None:
        return None
    h, w = frame_rgb.shape[:2]
    fx1, fy1, fx2, fy2 = bbox
    fw = fx2 - fx1
    fh = fy2 - fy1
    if fw <= 0 or fh <= 0:
        return None

    cx = (fx1 + fx2) / 2.0
    cy = (fy1 + fy2) / 2.0

    ring_side = int(round(BG_RING_SCALE * max(fw, fh)))
    ring_side = max(2, ring_side)
    rx1 = int(round(cx - ring_side / 2.0))
    ry1 = int(round(cy - ring_side / 2.0))
    rx2 = rx1 + ring_side
    ry2 = ry1 + ring_side
    ring_rect = safe_clip_rect(rx1, ry1, rx2, ry2, w, h)
    if ring_rect is None:
        return None
    rx1, ry1, rx2, ry2 = ring_rect

    ring = frame_rgb[ry1:ry2, rx1:rx2].copy()
    if ring.size == 0:
        return None

    mask_w = int(round(fw * BG_FACE_MASK_SCALE))
    mask_h = int(round(fh * BG_FACE_MASK_SCALE))
    mx1 = int(round(cx - mask_w / 2.0)) - rx1
    my1 = int(round(cy - mask_h / 2.0)) - ry1
    mx2 = mx1 + mask_w
    my2 = my1 + mask_h
    mx1 = max(0, min(mx1, ring.shape[1] - 1))
    my1 = max(0, min(my1, ring.shape[0] - 1))
    mx2 = max(1, min(mx2, ring.shape[1]))
    my2 = max(1, min(my2, ring.shape[0]))
    if mx2 > mx1 and my2 > my1:
        ring[my1:my2, mx1:mx2] = 0

    return Image.fromarray(ring)


@st.cache_data(show_spinner=False)
def _decode_video_frames_cached(file_bytes: bytes, suffix: str, fps_sample: int, max_frames: int):
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    cap = None
    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise RuntimeError("Could not open uploaded video.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps is None or fps <= 0:
            fps = 25.0
        frame_step = max(int(round(fps / float(fps_sample))), 1)

        frames = []
        frame_idx = 0
        while len(frames) < max_frames:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if frame_idx % frame_step == 0:
                frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            frame_idx += 1
        return frames
    finally:
        if cap is not None:
            cap.release()
        Path(tmp_path).unlink(missing_ok=True)


def run_video_inference(file_bytes, suffix, spatial_model, bg_model, temporal_model, preprocess, device, face_cascade):
    frames = _decode_video_frames_cached(file_bytes, suffix, FPS_SAMPLE, MAX_FRAMES)
    if len(frames) == 0:
        raise RuntimeError("No frames could be read from uploaded video.")

    spatial_frame_probs = []
    bg_frame_probs = []
    temporal_frame_probs = []
    face_detections = 0

    prev_resized = None
    for frame_rgb in frames:
        bbox = detect_face_bbox(frame_rgb, face_cascade)
        if bbox is not None:
            face_detections += 1

        face_img = crop_face(frame_rgb, bbox)
        if face_img is not None:
            spatial_frame_probs.append(infer_pil_image(spatial_model, device, face_img, preprocess))

        ring_img = crop_bg_ring(frame_rgb, bbox)
        if ring_img is not None:
            bg_frame_probs.append(infer_pil_image(bg_model, device, ring_img, preprocess))

        resized = cv2.resize(frame_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        if prev_resized is not None:
            diff = cv2.absdiff(resized, prev_resized)
            diff_img = Image.fromarray(diff)
            temporal_frame_probs.append(infer_pil_image(temporal_model, device, diff_img, preprocess))
        prev_resized = resized

    spatial_prob = float(np.mean(spatial_frame_probs)) if spatial_frame_probs else 0.5
    bg_prob = float(np.mean(bg_frame_probs)) if bg_frame_probs else 0.5
    temporal_prob = float(np.mean(temporal_frame_probs)) if temporal_frame_probs else 0.5

    debug = {
        "sampled_frames": len(frames),
        "face_detections": face_detections,
        "spatial_frame_probs": spatial_frame_probs,
        "temporal_frame_probs": temporal_frame_probs,
        "bg_frame_probs": bg_frame_probs,
        "notes": [],
    }
    return spatial_prob, temporal_prob, bg_prob, debug


def main() -> None:
    st.title("Deepfake Detection Demo")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = str(device)
    preprocess = get_preprocess()

    spatial_model = load_spatial_model(device_name)
    bg_model = load_bg_model(device_name)
    temporal_model = load_temporal_model(device_name)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if face_cascade.empty():
        st.error("Failed to load Haar cascade for face detection.")
        return

    uploaded_file = st.file_uploader(
        "Upload a video file",
        type=["mp4", "avi", "mov", "mkv"],
    )
    use_temporal = st.checkbox("Use temporal in borderline fusion", value=False)

    if uploaded_file is None:
        st.info("Upload a video to run prediction.")
        return

    file_ext = uploaded_file.name.lower().split(".")[-1]
    video_exts = {"mp4", "avi", "mov", "mkv"}
    if file_ext not in video_exts:
        st.error("Unsupported file type. Please upload a video.")
        return

    try:
        st.video(uploaded_file)
        file_bytes = uploaded_file.getvalue()
        file_hash = hashlib.sha256(file_bytes).hexdigest()
        st.caption(f"Video hash: {file_hash[:12]}...")
        suffix = "." + file_ext
        spatial_prob, temporal_prob, bg_prob, debug = run_video_inference(
            file_bytes,
            suffix,
            spatial_model,
            bg_model,
            temporal_model,
            preprocess,
            device,
            face_cascade,
        )
    except Exception as exc:
        st.error(f"Inference failed: {exc}")
        return

    p_face = float(spatial_prob)
    p_bg = float(bg_prob)
    p_temporal = float(temporal_prob)
    bg_available = len(debug["bg_frame_probs"]) > 0
    bg_used = bg_available

    if p_face >= FACE_CONF_HIGH or p_face <= FACE_CONF_LOW:
        rule_fired = "Face confident → baseline only"
        final_prob = p_face
        used_bg = False
    else:
        rule_fired = "Borderline → fused"
        if bg_available:
            if use_temporal:
                # Borderline fusion with optional temporal branch enabled.
                if bg_used:
                    final_prob = 0.7 * p_face + 0.2 * p_bg + W_TEMPORAL_BORDERLINE * p_temporal
                else:
                    final_prob = 0.9 * p_face + W_TEMPORAL_BORDERLINE * p_temporal
            else:
                # Required face-first default borderline rule.
                if bg_used:
                    final_prob = W_FACE * p_face + W_BG * p_bg
                else:
                    final_prob = p_face
        else:
            final_prob = p_face
        used_bg = bg_used and bg_available

    final_prob = float(final_prob)
    final_label = "FAKE" if final_prob >= THRESHOLD else "REAL"
    confidence = final_prob if final_label == "FAKE" else (1.0 - final_prob)

    st.subheader("Prediction Output")
    st.write(f"Rule fired: **{rule_fired}**")
    st.write(f"BG used: **{'yes' if used_bg else 'no'}**")
    st.write(f"p_face: **{p_face:.4f}**")
    st.write(f"p_bg: **{p_bg:.4f}**")
    st.write(f"p_final: **{final_prob:.4f}**")
    table_data = {"Metric": ["p_face", "p_bg", "p_final"], "Value": [f"{p_face:.4f}", f"{p_bg:.4f}", f"**{final_prob:.4f}**"]}
    st.table(table_data)
    st.write(f"Predicted label: **{final_label}**")
    st.write(f"Confidence score: **{confidence:.4f}**")

    with st.expander("Debug"):
        st.write(f"Use temporal in borderline fusion: {use_temporal}")
        st.write(f"Configured default borderline weights -> face={W_FACE:.3f}, bg={W_BG:.3f}")
        st.write(f"Configured temporal borderline weight (if enabled) -> {W_TEMPORAL_BORDERLINE:.3f}")
        if rule_fired == "Face confident → baseline only":
            st.write(f"Final computation: p_final = p_face = {p_face:.4f}")
        else:
            if use_temporal:
                if bg_used:
                    st.write(
                        "Final computation: "
                        f"0.7*{p_face:.4f} + 0.2*{p_bg:.4f} + {W_TEMPORAL_BORDERLINE:.1f}*{p_temporal:.4f} = {final_prob:.4f}"
                    )
                else:
                    st.write(
                        "Final computation: "
                        f"0.9*{p_face:.4f} + {W_TEMPORAL_BORDERLINE:.1f}*{p_temporal:.4f} = {final_prob:.4f}"
                    )
            else:
                if bg_used:
                    st.write(
                        "Final computation: "
                        f"{W_FACE:.1f}*{p_face:.4f} + {W_BG:.1f}*{p_bg:.4f} = {final_prob:.4f}"
                    )
                else:
                    st.write(f"Final computation: p_final = p_face = {p_face:.4f} (BG unavailable/insufficient)")
        st.write(f"Number of sampled frames: {debug['sampled_frames']}")
        st.write(f"Number of face detections: {debug['face_detections']}")
        st.write(f"Spatial per-frame probs (first 5): {debug['spatial_frame_probs'][:5]}")
        st.write(f"Temporal per-frame probs (first 5): {debug['temporal_frame_probs'][:5]}")
        st.write(f"Background ring per-frame probs (first 5): {debug['bg_frame_probs'][:5]}")
        if debug["notes"]:
            st.write("Notes:")
            for note in debug["notes"]:
                st.write(f"- {note}")


if __name__ == "__main__":
    main()

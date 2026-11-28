"""Extract face-masked background ring images with video-level split."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

from config import (
    BG_FACE_MASK_SCALE,
    BG_RING_SCALE,
    FAKE_DIR,
    FORCE_REEXTRACT_BG,
    FPS_SAMPLE,
    IMG_SIZE,
    MAX_VIDEOS_PER_CLASS,
    OUT_BG_DIR,
    REAL_DIR,
    SEED,
    SPLIT_RATIO,
    set_seed,
)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


@dataclass
class Counters:
    videos_processed: int = 0
    ring_frames_saved: int = 0
    frames_skipped_no_face: int = 0
    unreadable_videos: int = 0


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def ensure_output_dirs() -> None:
    for split in ("train", "val", "test"):
        for label in ("real", "fake"):
            (Path(OUT_BG_DIR) / split / label / "rings").mkdir(parents=True, exist_ok=True)


def bg_dataset_ready(min_jpg_per_split: int = 100) -> bool:
    root = Path(OUT_BG_DIR)
    split_dirs = [root / "train", root / "val", root / "test"]
    if not all(p.exists() and p.is_dir() for p in split_dirs):
        return False
    for split_dir in split_dirs:
        jpg_count = sum(1 for _ in split_dir.rglob("*.jpg"))
        if jpg_count <= min_jpg_per_split:
            return False
    return True


def list_videos(root_dir: str) -> List[Path]:
    root = Path(root_dir)
    if not root.exists():
        return []
    return sorted([p for p in root.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS])


def split_videos(videos: List[Path]) -> Dict[str, List[Path]]:
    rng = np.random.default_rng(SEED)
    shuffled = videos.copy()
    rng.shuffle(shuffled)

    if MAX_VIDEOS_PER_CLASS is not None:
        shuffled = shuffled[: int(MAX_VIDEOS_PER_CLASS)]

    train_ratio, val_ratio, _ = SPLIT_RATIO
    n_total = len(shuffled)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val : n_train + n_val + n_test],
    }


def _clip_rect(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> Optional[Tuple[int, int, int, int]]:
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(1, min(x2, w))
    y2 = max(1, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _best_face_bbox(detections: list, frame_w: int, frame_h: int) -> Optional[Tuple[int, int, int, int]]:
    best_key = None
    best_bbox = None
    for det in detections:
        rel = det.location_data.relative_bounding_box
        score = float(det.score[0]) if det.score else 0.0
        area = max(rel.width, 0.0) * max(rel.height, 0.0)
        key = (score, area)

        x1 = int(rel.xmin * frame_w)
        y1 = int(rel.ymin * frame_h)
        x2 = int((rel.xmin + rel.width) * frame_w)
        y2 = int((rel.ymin + rel.height) * frame_h)
        bbox = _clip_rect(x1, y1, x2, y2, frame_w, frame_h)
        if bbox is None:
            continue
        if best_key is None or key > best_key:
            best_key = key
            best_bbox = bbox
    return best_bbox


def make_bg_ring_from_frame(
    frame_bgr: np.ndarray,
    detector: mp.solutions.face_detection.FaceDetection,
) -> Optional[np.ndarray]:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    result = detector.process(frame_rgb)
    if not result.detections:
        return None

    frame_h, frame_w = frame_rgb.shape[:2]
    bbox = _best_face_bbox(result.detections, frame_w, frame_h)
    if bbox is None:
        return None

    fx1, fy1, fx2, fy2 = bbox
    fw = fx2 - fx1
    fh = fy2 - fy1
    if fw <= 0 or fh <= 0:
        return None

    fcx = (fx1 + fx2) / 2.0
    fcy = (fy1 + fy2) / 2.0

    ring_side = int(round(BG_RING_SCALE * max(fw, fh)))
    ring_side = max(ring_side, 2)
    rx1 = int(round(fcx - ring_side / 2.0))
    ry1 = int(round(fcy - ring_side / 2.0))
    rx2 = rx1 + ring_side
    ry2 = ry1 + ring_side
    ring_rect = _clip_rect(rx1, ry1, rx2, ry2, frame_w, frame_h)
    if ring_rect is None:
        return None

    rx1, ry1, rx2, ry2 = ring_rect
    ring_rgb = frame_rgb[ry1:ry2, rx1:rx2].copy()
    if ring_rgb.size == 0:
        return None

    mask_w = int(round(fw * BG_FACE_MASK_SCALE))
    mask_h = int(round(fh * BG_FACE_MASK_SCALE))
    mx1 = int(round(fcx - mask_w / 2.0)) - rx1
    my1 = int(round(fcy - mask_h / 2.0)) - ry1
    mx2 = mx1 + mask_w
    my2 = my1 + mask_h

    mx1 = max(0, min(mx1, ring_rgb.shape[1] - 1))
    my1 = max(0, min(my1, ring_rgb.shape[0] - 1))
    mx2 = max(1, min(mx2, ring_rgb.shape[1]))
    my2 = max(1, min(my2, ring_rgb.shape[0]))
    if mx2 > mx1 and my2 > my1:
        ring_rgb[my1:my2, mx1:mx2] = 0

    ring_rgb = cv2.resize(ring_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return ring_rgb


def process_video(
    video_path: Path,
    out_dir: Path,
    detector: mp.solutions.face_detection.FaceDetection,
    counters: Counters,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        counters.unreadable_videos += 1
        return

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps is None or fps <= 0:
            fps = 25.0
        frame_step = max(int(round(fps / float(FPS_SAMPLE))), 1)

        frame_idx = 0
        sampled_idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            if frame_idx % frame_step != 0:
                frame_idx += 1
                continue

            ring_rgb = make_bg_ring_from_frame(frame_bgr, detector)
            if ring_rgb is None:
                counters.frames_skipped_no_face += 1
                frame_idx += 1
                sampled_idx += 1
                continue

            out_name = f"{video_path.stem}_{sampled_idx:06d}.jpg"
            out_path = out_dir / out_name
            if not out_path.exists():
                ring_bgr = cv2.cvtColor(ring_rgb, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(out_path), ring_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                counters.ring_frames_saved += 1

            frame_idx += 1
            sampled_idx += 1

        counters.videos_processed += 1

    except Exception:
        counters.unreadable_videos += 1
        logging.exception("Error processing video: %s", video_path)
    finally:
        cap.release()


def run_class_pipeline(
    label_name: str,
    source_dir: str,
    detector: mp.solutions.face_detection.FaceDetection,
    counters: Counters,
) -> None:
    videos = list_videos(source_dir)
    if len(videos) == 0:
        logging.warning("No videos found in %s for class '%s'", source_dir, label_name)
        return

    split_map = split_videos(videos)
    logging.info(
        "%s videos -> train: %d, val: %d, test: %d",
        label_name,
        len(split_map["train"]),
        len(split_map["val"]),
        len(split_map["test"]),
    )

    for split, video_list in split_map.items():
        out_dir = Path(OUT_BG_DIR) / split / label_name / "rings"
        for video_path in tqdm(video_list, desc=f"{label_name}-{split}", unit="video"):
            process_video(video_path, out_dir, detector, counters)


def main() -> None:
    setup_logging()
    set_seed(SEED)

    if not FORCE_REEXTRACT_BG and bg_dataset_ready(min_jpg_per_split=100):
        print("Background ring dataset already exists. Exiting (set FORCE_REEXTRACT_BG=True to overwrite).")
        return

    ensure_output_dirs()

    counters = Counters()
    mp_face_detection = mp.solutions.face_detection
    with mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5) as detector:
        run_class_pipeline("real", REAL_DIR, detector, counters)
        run_class_pipeline("fake", FAKE_DIR, detector, counters)

    logging.info("=== Background ring extraction complete ===")
    logging.info("Videos processed: %d", counters.videos_processed)
    logging.info("Ring frames saved: %d", counters.ring_frames_saved)
    logging.info("Frames skipped (no face): %d", counters.frames_skipped_no_face)
    logging.info("Unreadable/corrupt videos: %d", counters.unreadable_videos)
    logging.info("Output root: %s", os.path.abspath(OUT_BG_DIR))


if __name__ == "__main__":
    main()

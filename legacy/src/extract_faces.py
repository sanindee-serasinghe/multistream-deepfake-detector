"""Extract 224x224 face crops from DFD videos with video-level split."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

from config import (
    FAKE_DIR,
    FPS_SAMPLE,
    IMG_SIZE,
    MAX_VIDEOS_PER_CLASS,
    OUT_DATA_DIR,
    REAL_DIR,
    SEED,
    SPLIT_RATIO,
    set_seed,
)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


@dataclass
class Counters:
    videos_processed: int = 0
    frames_saved: int = 0
    frames_skipped_no_face: int = 0
    unreadable_videos: int = 0


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def list_videos(root_dir: str) -> List[Path]:
    root = Path(root_dir)
    if not root.exists():
        return []
    files = []
    for item in root.iterdir():
        if item.is_file() and item.suffix.lower() in VIDEO_EXTENSIONS:
            files.append(item)
    return sorted(files)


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


def ensure_output_dirs() -> None:
    for split in ("train", "val", "test"):
        for label in ("real", "fake"):
            out_dir = Path(OUT_DATA_DIR) / split / label / "faces"
            out_dir.mkdir(parents=True, exist_ok=True)


def _safe_bbox(
    bbox, frame_width: int, frame_height: int
) -> Tuple[int, int, int, int] | None:
    x1 = int(bbox.xmin * frame_width)
    y1 = int(bbox.ymin * frame_height)
    w = int(bbox.width * frame_width)
    h = int(bbox.height * frame_height)

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame_width, x1 + w)
    y2 = min(frame_height, y1 + h)

    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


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
        saved_from_video = 0

        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            if frame_idx % frame_step != 0:
                frame_idx += 1
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            result = detector.process(frame_rgb)

            if not result.detections:
                counters.frames_skipped_no_face += 1
                frame_idx += 1
                continue

            best_det = max(result.detections, key=lambda d: d.score[0] if d.score else 0.0)
            rel_bbox = best_det.location_data.relative_bounding_box
            h, w = frame_rgb.shape[:2]
            bbox = _safe_bbox(rel_bbox, w, h)

            if bbox is None:
                counters.frames_skipped_no_face += 1
                frame_idx += 1
                continue

            x1, y1, x2, y2 = bbox
            face = frame_bgr[y1:y2, x1:x2]
            if face.size == 0:
                counters.frames_skipped_no_face += 1
                frame_idx += 1
                continue

            face = cv2.resize(face, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            out_name = f"{video_path.stem}_f{frame_idx:06d}.jpg"
            out_path = out_dir / out_name
            cv2.imwrite(str(out_path), face, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            counters.frames_saved += 1
            saved_from_video += 1
            frame_idx += 1

        counters.videos_processed += 1
        if saved_from_video == 0:
            logging.warning("No faces saved from video: %s", video_path.name)

    except Exception:
        counters.unreadable_videos += 1
        logging.exception("Error while processing video: %s", video_path)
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
        out_dir = Path(OUT_DATA_DIR) / split / label_name / "faces"
        desc = f"{label_name}-{split}"
        for video_path in tqdm(video_list, desc=desc, unit="video"):
            process_video(video_path, out_dir, detector, counters)


def main() -> None:
    setup_logging()
    set_seed(SEED)
    ensure_output_dirs()

    if REAL_DIR == "SET_ME" or FAKE_DIR == "SET_ME":
        raise ValueError("Please set REAL_DIR and FAKE_DIR in src/config.py before running.")

    counters = Counters()
    mp_face_detection = mp.solutions.face_detection
    with mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5) as detector:
        run_class_pipeline("real", REAL_DIR, detector, counters)
        run_class_pipeline("fake", FAKE_DIR, detector, counters)

    logging.info("=== Extraction complete ===")
    logging.info("Videos processed: %d", counters.videos_processed)
    logging.info("Frames saved: %d", counters.frames_saved)
    logging.info("Frames skipped (no face): %d", counters.frames_skipped_no_face)
    logging.info("Unreadable/corrupt videos: %d", counters.unreadable_videos)
    logging.info("Output root: %s", os.path.abspath(OUT_DATA_DIR))


if __name__ == "__main__":
    main()

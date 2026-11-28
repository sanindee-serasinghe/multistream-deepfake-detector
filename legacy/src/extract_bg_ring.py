"""Extract face-masked background ring images with video-level split."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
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
from face_detector import (
    BlazeFaceDetector,
    FaceFinder,
    render_background_ring,
    select_ring_face,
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


def make_bg_ring_from_frame(
    frame_bgr: np.ndarray,
    detector: FaceFinder,
) -> Optional[np.ndarray]:
    frame_h, frame_w = frame_bgr.shape[:2]
    chosen = select_ring_face(detector.detect(frame_bgr), frame_w, frame_h)
    if chosen is None:
        return None
    return render_background_ring(
        frame_bgr,
        chosen,
        img_size=IMG_SIZE,
        ring_scale=BG_RING_SCALE,
        mask_scale=BG_FACE_MASK_SCALE,
    )


def process_video(
    video_path: Path,
    out_dir: Path,
    detector: FaceFinder,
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
    detector: FaceFinder,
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
    # model_selection=1 in the Colab run: BlazeFace full-range, confidence 0.5.
    with BlazeFaceDetector() as detector:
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

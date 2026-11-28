"""Extract temporal optical-flow magnitude images with video-level splitting."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from tqdm import tqdm

from config import (
    FAKE_DIR,
    FPS_SAMPLE,
    IMG_SIZE,
    MAX_VIDEOS_PER_CLASS,
    OUT_TEMPORAL_DIR,
    REAL_DIR,
    SEED,
    SPLIT_RATIO,
    set_seed,
)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
FORCE_REEXTRACT = False


@dataclass
class Counters:
    videos_processed: int = 0
    diff_frames_saved: int = 0
    skipped_videos_too_short: int = 0
    unreadable_videos: int = 0


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def ensure_output_dirs() -> None:
    for split in ("train", "val", "test"):
        for label in ("real", "fake"):
            out_dir = Path(OUT_TEMPORAL_DIR) / split / label / "diffs"
            out_dir.mkdir(parents=True, exist_ok=True)


def temporal_dataset_ready(min_jpg_per_split: int = 100) -> bool:
    root = Path(OUT_TEMPORAL_DIR)
    split_dirs = [root / "train", root / "val", root / "test"]
    if not all(split_dir.exists() and split_dir.is_dir() for split_dir in split_dirs):
        return False

    for split_dir in split_dirs:
        jpg_count = sum(1 for _ in split_dir.rglob("*.jpg"))
        if jpg_count < min_jpg_per_split:
            return False
    return True


def list_videos(root_dir: str) -> List[Path]:
    root = Path(root_dir)
    if not root.exists():
        return []
    return sorted(
        [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
    )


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

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def process_video(
    video_path: Path,
    out_dir: Path,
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
        sampled_frames_count = 0
        prev_gray: np.ndarray | None = None

        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            if frame_idx % frame_step != 0:
                frame_idx += 1
                continue

            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            sampled_frames_count += 1

            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray,
                    gray,
                    None,
                    pyr_scale=0.5,
                    levels=3,
                    winsize=15,
                    iterations=3,
                    poly_n=5,
                    poly_sigma=1.2,
                    flags=0,
                )
                mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
                mag_img = mag_norm.astype("uint8")
                out_name = f"{video_path.stem}_{sampled_idx:06d}.jpg"
                out_path = out_dir / out_name

                if not out_path.exists():
                    cv2.imwrite(str(out_path), mag_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    counters.diff_frames_saved += 1

            prev_gray = gray
            frame_idx += 1
            sampled_idx += 1

        counters.videos_processed += 1
        if sampled_frames_count < 2:
            counters.skipped_videos_too_short += 1

    except Exception:
        counters.unreadable_videos += 1
        logging.exception("Error processing video: %s", video_path)
    finally:
        cap.release()


def run_class(
    label_name: str,
    source_dir: str,
    counters: Counters,
) -> None:
    videos = list_videos(source_dir)
    if len(videos) == 0:
        logging.warning("No videos found for class '%s' in %s", label_name, source_dir)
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
        out_dir = Path(OUT_TEMPORAL_DIR) / split / label_name / "diffs"
        desc = f"{label_name}-{split}"
        for video_path in tqdm(video_list, desc=desc, unit="video"):
            process_video(video_path, out_dir, counters)


def main() -> None:
    setup_logging()
    set_seed(SEED)

    if not FORCE_REEXTRACT and temporal_dataset_ready(min_jpg_per_split=100):
        print("Temporal dataset already exists. Exiting (set FORCE_REEXTRACT=True to overwrite).")
        return

    ensure_output_dirs()

    counters = Counters()
    run_class("real", REAL_DIR, counters)
    run_class("fake", FAKE_DIR, counters)

    logging.info("=== Temporal extraction complete ===")
    logging.info("Videos processed: %d", counters.videos_processed)
    logging.info("Diff frames saved: %d", counters.diff_frames_saved)
    logging.info("Skipped videos (too short/no frames): %d", counters.skipped_videos_too_short)
    logging.info("Unreadable/corrupt videos: %d", counters.unreadable_videos)
    logging.info("Output root: %s", os.path.abspath(OUT_TEMPORAL_DIR))


if __name__ == "__main__":
    main()

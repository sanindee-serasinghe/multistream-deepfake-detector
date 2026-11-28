"""Extract 224x224 face crops from DFD videos with video-level split."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
from tqdm import tqdm

from config import (
    FAKE_DIR,
    FPS_SAMPLE,
    IMG_SIZE,
    OUT_DATA_DIR,
    REAL_DIR,
    SEED,
    set_seed,
)
from data_utils import list_videos, setup_logging, split_videos
from face_detector import BlazeFaceDetector, FaceFinder, crop_face_bgr, select_crop_face

@dataclass
class Counters:
    videos_processed: int = 0
    frames_saved: int = 0
    frames_skipped_no_face: int = 0
    unreadable_videos: int = 0


def ensure_output_dirs() -> None:
    for split in ("train", "val", "test"):
        for label in ("real", "fake"):
            out_dir = Path(OUT_DATA_DIR) / split / label / "faces"
            out_dir.mkdir(parents=True, exist_ok=True)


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
        saved_from_video = 0

        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            if frame_idx % frame_step != 0:
                frame_idx += 1
                continue

            chosen = select_crop_face(detector.detect(frame_bgr))
            face = None if chosen is None else crop_face_bgr(frame_bgr, chosen, img_size=IMG_SIZE)
            if face is None:
                counters.frames_skipped_no_face += 1
                frame_idx += 1
                continue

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
    # model_selection=1 in the Colab run: BlazeFace full-range, confidence 0.5.
    with BlazeFaceDetector() as detector:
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

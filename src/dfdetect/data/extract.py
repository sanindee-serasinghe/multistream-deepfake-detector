"""Extract face crops, background rings, and optical-flow magnitude images.

Sampling, filenames, JPEG quality, and the "dataset already there" guards
follow the three legacy extract scripts. Face and ring geometry is
``dfdetect.data.face``. Videos must sit directly in the real directory and
the fake directory; the dataset itself is not part of this repository.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dfdetect.config import Config
from dfdetect.data.flow import flow_magnitude
from dfdetect.data.ids import VIDEO_EXTENSIONS, list_videos, split_videos

logger = logging.getLogger("dfdetect")


@dataclass
class Counters:
    videos_processed: int = 0
    frames_saved: int = 0
    frames_skipped_no_face: int = 0
    skipped_videos_too_short: int = 0
    unreadable_videos: int = 0


def extract_stream(cfg: Config, kind: str, *, force: bool = False) -> Counters:
    """Run one extractor. ``kind`` is ``faces``, ``rings``, or ``flow``."""
    if kind not in {"faces", "rings", "flow"}:
        raise ValueError(f"Unknown extract target {kind!r}. Expected faces, rings, or flow.")
    _setup_logging()
    if kind == "rings" and _skip_existing(force, cfg.force_reextract_bg, cfg.bg_dir, "gt"):
        print(
            "Background ring dataset already exists. "
            "Exiting (pass --force or set force_reextract_bg to overwrite)."
        )
        return Counters()
    if kind == "flow" and _skip_existing(force, cfg.force_reextract_flow, cfg.temporal_dir, "ge"):
        print(
            "Temporal dataset already exists. "
            "Exiting (pass --force or set force_reextract_flow to overwrite)."
        )
        return Counters()

    real = _require_videos(cfg.real_dir, "Real")
    fake = _require_videos(cfg.fake_dir, "Fake")
    from dfdetect.config import set_seed

    set_seed(cfg.seed)
    if kind == "faces":
        return _extract_faces(cfg, real, fake)
    if kind == "rings":
        return _extract_rings(cfg, real, fake)
    return _extract_flow(cfg, real, fake)


def _skip_existing(force: bool, configured: bool, root: Path, minimum: str) -> bool:
    """True when the legacy extractor would return without reading videos."""
    if force or configured:
        return False
    return _dataset_ready(root, minimum=minimum)


def _extract_faces(cfg: Config, real: list[Path], fake: list[Path]) -> Counters:
    detector_cls = _load_detector()
    _ensure_dirs(cfg.data_root, "faces")
    counters = Counters()
    with detector_cls() as detector:
        _run_labeled(cfg, "faces", real, fake, counters, detector, cfg.data_root, "faces")
    _log_summary("Extraction complete", counters, cfg.data_root, "Frames saved")
    return counters


def _extract_rings(cfg: Config, real: list[Path], fake: list[Path]) -> Counters:
    detector_cls = _load_detector()
    _ensure_dirs(cfg.bg_dir, "rings")
    counters = Counters()
    with detector_cls() as detector:
        _run_labeled(cfg, "rings", real, fake, counters, detector, cfg.bg_dir, "rings")
    _log_summary("Background ring extraction complete", counters, cfg.bg_dir, "Ring frames saved")
    return counters


def _extract_flow(cfg: Config, real: list[Path], fake: list[Path]) -> Counters:
    _require_cv2()
    _ensure_dirs(cfg.temporal_dir, "diffs")
    counters = Counters()
    _run_labeled(cfg, "flow", real, fake, counters, None, cfg.temporal_dir, "diffs")
    _log_summary("Temporal extraction complete", counters, cfg.temporal_dir, "Diff frames saved")
    return counters


def _run_labeled(
    cfg: Config,
    kind: str,
    real: list[Path],
    fake: list[Path],
    counters: Counters,
    detector,
    root: Path,
    subdir: str,
) -> None:
    for label, videos in (("real", real), ("fake", fake)):
        split_map = split_videos(
            videos,
            seed=cfg.seed,
            max_videos=cfg.max_videos_per_class,
            split_ratio=cfg.split_ratio,
        )
        logger.info(
            "%s videos -> train: %d, val: %d, test: %d",
            label,
            len(split_map["train"]),
            len(split_map["val"]),
            len(split_map["test"]),
        )
        for split, video_list in split_map.items():
            out_dir = root / split / label / subdir
            for video_path in _progress(video_list, f"{label}-{split}"):
                if kind == "faces":
                    process_face_video(video_path, out_dir, detector, counters, cfg)
                elif kind == "rings":
                    process_ring_video(video_path, out_dir, detector, counters, cfg)
                else:
                    process_flow_video(video_path, out_dir, counters, cfg)


def process_face_video(
    video_path: Path,
    out_dir: Path,
    detector,
    counters: Counters,
    cfg: Config,
) -> None:
    """Write 224 face crops. Existing files are overwritten, as in extract_faces."""
    from dfdetect.data.face import crop_face_bgr, select_crop_face

    cv2 = _require_cv2()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        counters.unreadable_videos += 1
        return
    try:
        frame_step = _frame_step(cap, cfg.fps_sample)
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
            face = None if chosen is None else crop_face_bgr(frame_bgr, chosen, img_size=cfg.img_size)
            if face is None:
                counters.frames_skipped_no_face += 1
                frame_idx += 1
                continue
            out_path = out_dir / f"{video_path.stem}_f{frame_idx:06d}.jpg"
            _write_jpeg(cv2, out_path, face)
            counters.frames_saved += 1
            saved_from_video += 1
            frame_idx += 1
        counters.videos_processed += 1
        if saved_from_video == 0:
            logger.warning("No faces saved from video: %s", video_path.name)
    except Exception:
        counters.unreadable_videos += 1
        logger.exception("Error while processing video: %s", video_path)
    finally:
        cap.release()


def process_ring_video(
    video_path: Path,
    out_dir: Path,
    detector,
    counters: Counters,
    cfg: Config,
) -> None:
    """Write background rings. An existing JPEG is left in place and not counted."""
    from dfdetect.data.face import render_background_ring, select_ring_face

    cv2 = _require_cv2()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        counters.unreadable_videos += 1
        return
    try:
        frame_step = _frame_step(cap, cfg.fps_sample)
        frame_idx = 0
        sampled_idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if frame_idx % frame_step != 0:
                frame_idx += 1
                continue
            frame_h, frame_w = frame_bgr.shape[:2]
            chosen = select_ring_face(detector.detect(frame_bgr), frame_w, frame_h)
            ring_rgb = None
            if chosen is not None:
                ring_rgb = render_background_ring(
                    frame_bgr,
                    chosen,
                    img_size=cfg.img_size,
                    ring_scale=cfg.ring_scale,
                    mask_scale=cfg.face_mask_scale,
                )
            if ring_rgb is None:
                counters.frames_skipped_no_face += 1
                frame_idx += 1
                sampled_idx += 1
                continue
            out_path = out_dir / f"{video_path.stem}_{sampled_idx:06d}.jpg"
            if not out_path.exists():
                ring_bgr = cv2.cvtColor(ring_rgb, cv2.COLOR_RGB2BGR)
                _write_jpeg(cv2, out_path, ring_bgr)
                counters.frames_saved += 1
            frame_idx += 1
            sampled_idx += 1
        counters.videos_processed += 1
    except Exception:
        counters.unreadable_videos += 1
        logger.exception("Error processing video: %s", video_path)
    finally:
        cap.release()


def process_flow_video(
    video_path: Path,
    out_dir: Path,
    counters: Counters,
    cfg: Config,
) -> None:
    """Write optical-flow magnitude images. An existing JPEG is left in place."""
    cv2 = _require_cv2()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        counters.unreadable_videos += 1
        return
    try:
        frame_step = _frame_step(cap, cfg.fps_sample)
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
            gray = cv2.resize(gray, (cfg.img_size, cfg.img_size), interpolation=cv2.INTER_AREA)
            sampled_frames_count += 1
            if prev_gray is not None:
                mag_img = flow_magnitude(prev_gray, gray)
                out_path = out_dir / f"{video_path.stem}_{sampled_idx:06d}.jpg"
                if not out_path.exists():
                    _write_jpeg(cv2, out_path, mag_img)
                    counters.frames_saved += 1
            prev_gray = gray
            frame_idx += 1
            sampled_idx += 1
        counters.videos_processed += 1
        if sampled_frames_count < 2:
            counters.skipped_videos_too_short += 1
    except Exception:
        counters.unreadable_videos += 1
        logger.exception("Error processing video: %s", video_path)
    finally:
        cap.release()


def _frame_step(cap, fps_sample: float) -> int:
    fps = cap.get(_require_cv2().CAP_PROP_FPS)
    if fps is None or fps <= 0:
        fps = 25.0
    return max(int(round(fps / float(fps_sample))), 1)


def _write_jpeg(cv2, path: Path, image: np.ndarray) -> None:
    cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])


def _require_videos(path: Path, kind: str) -> list[Path]:
    if not path.exists():
        env = "DFD_REAL_DIR" if kind == "Real" else "DFD_FAKE_DIR"
        field = "real_dir" if kind == "Real" else "fake_dir"
        raise FileNotFoundError(
            f"{kind} video directory does not exist: {path}. "
            "The DeepFakeDetection dataset is not included in this repository. "
            f"Set {env} or {field} in the config to the folder of {kind.lower()} videos."
        )
    if not path.is_dir():
        raise FileNotFoundError(f"{kind} video path is not a directory: {path}.")
    videos = list_videos(path)
    if not videos:
        extensions = ", ".join(sorted(VIDEO_EXTENSIONS))
        raise FileNotFoundError(
            f"No videos ({extensions}) found directly in {path}. "
            "Files in subfolders are not listed. "
            f"Point the {kind.lower()} directory at the folder that holds the videos."
        )
    return videos


def _ensure_dirs(root: Path, subdir: str) -> None:
    for split in ("train", "val", "test"):
        for label in ("real", "fake"):
            (root / split / label / subdir).mkdir(parents=True, exist_ok=True)


def _dataset_ready(root: Path, *, minimum: str) -> bool:
    """Legacy skip guard.

    Flow is ready when every split has at least 100 JPEGs (``>=``). Rings
    are ready when every split has more than 100 (``>``). The two scripts
    used those different comparisons; both are kept.
    """
    split_dirs = [root / "train", root / "val", root / "test"]
    if not all(path.exists() and path.is_dir() for path in split_dirs):
        return False
    for split_dir in split_dirs:
        jpg_count = sum(1 for _ in split_dir.rglob("*.jpg"))
        if minimum == "ge" and jpg_count < 100:
            return False
        if minimum == "gt" and jpg_count <= 100:
            return False
    return True


def _load_detector():
    try:
        from dfdetect.data.face import BlazeFaceDetector
    except ImportError as exc:
        raise RuntimeError(
            "Face and ring extraction need the extract extra "
            "(mediapipe, opencv, tqdm). Install it with: pip install -e '.[extract]'"
        ) from exc
    return BlazeFaceDetector


def _require_cv2():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Extraction needs OpenCV. Install the extract extra: pip install -e '.[extract]'"
        ) from exc
    return cv2


def _progress(items: list[Path], desc: str):
    try:
        from tqdm import tqdm
    except ImportError:
        return items
    return tqdm(items, desc=desc, unit="video")


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def _log_summary(title: str, counters: Counters, root: Path, saved_label: str) -> None:
    logger.info("=== %s ===", title)
    logger.info("Videos processed: %d", counters.videos_processed)
    logger.info("%s: %d", saved_label, counters.frames_saved)
    logger.info("Frames skipped (no face): %d", counters.frames_skipped_no_face)
    if counters.skipped_videos_too_short:
        logger.info("Skipped videos (too short/no frames): %d", counters.skipped_videos_too_short)
    logger.info("Unreadable/corrupt videos: %d", counters.unreadable_videos)
    logger.info("Output root: %s", root.resolve())

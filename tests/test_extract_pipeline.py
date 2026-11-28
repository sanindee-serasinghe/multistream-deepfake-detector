"""Synthetic-video extraction with a stand-in detector. No MediaPipe."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import config
import extract_bg_ring
import extract_faces
from face_detector import IMG_SIZE, MASK_SCALE, RING_SCALE, FaceBox


class _Faces:
    def __init__(self, boxes: list[FaceBox]) -> None:
        self.boxes = boxes

    def detect(self, frame_bgr: np.ndarray) -> list[FaceBox]:
        del frame_bgr
        return list(self.boxes)


class _Entered:
    def __init__(self, seen: dict[str, bool]) -> None:
        self._seen = seen

    def __enter__(self) -> _Entered:
        self._seen["entered"] = True
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None

    def detect(self, frame_bgr: np.ndarray) -> list[FaceBox]:
        del frame_bgr
        return []


def _write_clip(path: Path, frames: list[np.ndarray]) -> None:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (width, height))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()


def _painted_frame() -> np.ndarray:
    frame = np.zeros((100, 200, 3), np.uint8)
    frame[:, :100] = (0, 0, 255)
    frame[:, 100:] = (255, 0, 0)
    return frame


def test_crop_constants_match_config() -> None:
    assert IMG_SIZE == config.IMG_SIZE == 224
    assert RING_SCALE == config.BG_RING_SCALE == 1.6
    assert MASK_SCALE == config.BG_FACE_MASK_SCALE == 1.05


def test_face_pipeline_writes_a_224_crop(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    _write_clip(video, [_painted_frame() for _ in range(4)])
    out_dir = tmp_path / "faces"
    out_dir.mkdir()
    # Left half of the 200x100 frame. FPS is 10 and FPS_SAMPLE is 1, so
    # only frame 0 is kept.
    box = FaceBox(score=0.91, relative=(0.0, 0.0, 0.5, 1.0))
    counters = extract_faces.Counters()
    extract_faces.process_video(video, out_dir, _Faces([box]), counters)

    saved = list(out_dir.glob("*.jpg"))
    assert counters.videos_processed == 1
    assert counters.frames_saved == 1
    assert counters.frames_skipped_no_face == 0
    assert len(saved) == 1
    image = cv2.imread(str(saved[0]))
    assert image is not None
    assert image.shape == (224, 224, 3)
    assert image[:, :, 2].mean() > 200


def test_face_pipeline_counts_frames_with_no_detection(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    _write_clip(video, [_painted_frame()])
    out_dir = tmp_path / "faces"
    out_dir.mkdir()
    counters = extract_faces.Counters()
    extract_faces.process_video(video, out_dir, _Faces([]), counters)
    assert counters.frames_saved == 0
    assert counters.frames_skipped_no_face == 1
    assert list(out_dir.glob("*.jpg")) == []


def test_unreadable_video_is_counted(tmp_path: Path) -> None:
    bogus = tmp_path / "notes.txt"
    bogus.write_text("not a video")
    counters = extract_faces.Counters()
    extract_faces.process_video(bogus, tmp_path, _Faces([]), counters)
    assert counters.unreadable_videos == 1
    assert counters.videos_processed == 0


def test_ring_pipeline_writes_a_masked_224_image(tmp_path: Path) -> None:
    frame = np.full((80, 100, 3), 255, np.uint8)
    video = tmp_path / "clip.mp4"
    _write_clip(video, [frame, frame])
    out_dir = tmp_path / "rings"
    out_dir.mkdir()
    box = FaceBox(score=0.88, relative=(0.10, 0.20, 0.40, 0.50))
    counters = extract_bg_ring.Counters()
    extract_bg_ring.process_video(video, out_dir, _Faces([box]), counters)

    saved = list(out_dir.glob("*.jpg"))
    assert counters.ring_frames_saved == 1
    assert len(saved) == 1
    image = cv2.imread(str(saved[0]))
    assert image is not None
    assert image.shape == (224, 224, 3)
    assert image.min() == 0
    assert image.max() > 0


def test_extract_mains_construct_the_shared_detector(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, bool] = {}

    def _factory() -> _Entered:
        return _Entered(seen)

    monkeypatch.setattr(extract_faces, "OUT_DATA_DIR", str(tmp_path / "faces"))
    monkeypatch.setattr(extract_faces, "REAL_DIR", str(tmp_path / "real"))
    monkeypatch.setattr(extract_faces, "FAKE_DIR", str(tmp_path / "fake"))
    monkeypatch.setattr(extract_faces, "BlazeFaceDetector", _factory)
    extract_faces.main()
    assert seen["entered"] is True

    seen.clear()
    monkeypatch.setattr(extract_bg_ring, "OUT_BG_DIR", str(tmp_path / "rings"))
    monkeypatch.setattr(extract_bg_ring, "REAL_DIR", str(tmp_path / "real"))
    monkeypatch.setattr(extract_bg_ring, "FAKE_DIR", str(tmp_path / "fake"))
    monkeypatch.setattr(extract_bg_ring, "BlazeFaceDetector", _factory)
    extract_bg_ring.main()
    assert seen["entered"] is True

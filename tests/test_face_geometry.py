"""Box, crop, and background-ring geometry, without a face detector.

The expected numbers are the formulas from the pre-Tasks extractors
(``extract_faces._safe_bbox`` and ``extract_bg_ring``), including the places
those two formulas disagree.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from face_detector import (
    MODEL_SHA256,
    MODEL_URL,
    FaceBox,
    crop_face_bgr,
    ensure_face_model,
    face_crop_rectangle,
    render_background_ring,
    ring_face_rectangle,
    ring_layout,
    select_crop_face,
    select_ring_face,
)


def _clip_rect(x1: int, y1: int, x2: int, y2: int, w: int, h: int):
    """Original ``extract_bg_ring._clip_rect``."""
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(1, min(x2, w))
    y2 = max(1, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _original_face_rect(xmin, ymin, bw, bh, frame_w, frame_h):
    x1 = int(xmin * frame_w)
    y1 = int(ymin * frame_h)
    width = int(bw * frame_w)
    height = int(bh * frame_h)
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame_w, x1 + width)
    y2 = min(frame_h, y1 + height)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _original_ring(frame_bgr, xmin, ymin, bw, bh, ring_scale=1.6, mask_scale=1.05):
    """Original ``make_bg_ring_from_frame`` body, given one relative box."""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_h, frame_w = frame_rgb.shape[:2]
    x1 = int(xmin * frame_w)
    y1 = int(ymin * frame_h)
    x2 = int((xmin + bw) * frame_w)
    y2 = int((ymin + bh) * frame_h)
    face = _clip_rect(x1, y1, x2, y2, frame_w, frame_h)
    if face is None:
        return None
    fx1, fy1, fx2, fy2 = face
    fw = fx2 - fx1
    fh = fy2 - fy1
    if fw <= 0 or fh <= 0:
        return None
    fcx = (fx1 + fx2) / 2.0
    fcy = (fy1 + fy2) / 2.0
    ring_side = max(int(round(ring_scale * max(fw, fh))), 2)
    rx1 = int(round(fcx - ring_side / 2.0))
    ry1 = int(round(fcy - ring_side / 2.0))
    ring = _clip_rect(rx1, ry1, rx1 + ring_side, ry1 + ring_side, frame_w, frame_h)
    if ring is None:
        return None
    rx1, ry1, rx2, ry2 = ring
    ring_rgb = frame_rgb[ry1:ry2, rx1:rx2].copy()
    if ring_rgb.size == 0:
        return None
    mask_w = int(round(fw * mask_scale))
    mask_h = int(round(fh * mask_scale))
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
    return cv2.resize(ring_rgb, (224, 224), interpolation=cv2.INTER_AREA)


def test_face_and_ring_rects_for_an_interior_box() -> None:
    # Frame 100x80. Relative box xmin=0.10, ymin=0.20, w=0.40, h=0.50.
    box = FaceBox(score=0.9, relative=(0.10, 0.20, 0.40, 0.50))
    assert face_crop_rectangle(box, 100, 80) == (10, 16, 50, 56)
    layout = ring_layout(box, 100, 80)
    assert layout is not None
    assert layout.face == (10, 16, 50, 56)
    assert layout.ring == (0, 4, 62, 68)
    # 1.05x the 40px face, centred, then shifted into the ring crop.
    assert layout.mask == (9, 11, 51, 53)


def test_negative_origin_shifts_the_face_crop_but_not_the_ring_edge() -> None:
    # xmin=-0.10, width=0.30 on a 100px frame.
    # Face crop clamps x to 0 and keeps the truncated width, so x2 stays 30.
    # Ring uses int((xmin + width) * frame_w) = 20, then clips.
    box = FaceBox(score=0.8, relative=(-0.10, 0.0, 0.30, 0.20))
    assert face_crop_rectangle(box, 100, 100) == (0, 0, 30, 20)
    assert ring_face_rectangle(box, 100, 100) == (0, 0, 20, 20)


def test_relative_ring_edge_can_be_one_pixel_past_the_split_truncation() -> None:
    # int(0.1059*1000)+int(0.2019*1000) = 105+201 = 306
    # int((0.1059+0.2019)*1000) = int(307.8) = 307
    box = FaceBox(score=0.7, relative=(0.1059, 0.0, 0.2019, 0.10))
    assert face_crop_rectangle(box, 1000, 1000) == (105, 0, 306, 100)
    assert ring_face_rectangle(box, 1000, 1000) == (105, 0, 307, 100)

    # A Tasks pixel box has already dropped the fraction, so both edges
    # use origin and origin+size. 13/720 would round-trip to 12 via float.
    pixels = FaceBox(score=0.7, pixels=(13, 0, 10, 10))
    assert face_crop_rectangle(pixels, 720, 480) == (13, 0, 23, 10)
    same_width = FaceBox(score=0.7, pixels=(105, 0, 201, 100))
    assert ring_face_rectangle(same_width, 1000, 1000) == (105, 0, 306, 100)


def test_tasks_pixel_box_keeps_the_negative_origin_shift() -> None:
    box = FaceBox(score=0.6, pixels=(-10, 0, 30, 20))
    assert face_crop_rectangle(box, 100, 100) == (0, 0, 30, 20)
    assert ring_face_rectangle(box, 100, 100) == (0, 0, 20, 20)


def test_empty_and_offscreen_boxes_are_dropped() -> None:
    empty = FaceBox(score=0.9, relative=(0.5, 0.5, 0.0, 0.2))
    assert face_crop_rectangle(empty, 100, 100) is None
    assert ring_face_rectangle(empty, 100, 100) is None
    offscreen = FaceBox(score=0.9, relative=(2.0, 0.0, 0.1, 0.2))
    assert face_crop_rectangle(offscreen, 100, 100) is None


def test_rendered_ring_matches_the_original_formula() -> None:
    frame = np.zeros((80, 100, 3), np.uint8)
    frame[..., 0] = np.arange(100, dtype=np.uint8)[None, :]
    frame[..., 1] = np.arange(80, dtype=np.uint8)[:, None]
    frame[..., 2] = 127
    box = FaceBox(score=0.9, relative=(0.10, 0.20, 0.40, 0.50))
    got = render_background_ring(frame, box)
    expected = _original_ring(frame, 0.10, 0.20, 0.40, 0.50)
    assert got is not None and expected is not None
    assert got.shape == (224, 224, 3)
    assert np.array_equal(got, expected)

    # The mask is black and the surround is not, including after the resize.
    assert got.min() == 0
    assert got.max() > 0


def test_face_crop_is_224_and_comes_from_the_box() -> None:
    frame = np.zeros((100, 200, 3), np.uint8)
    frame[:, :100] = (0, 0, 255)
    frame[:, 100:] = (255, 0, 0)
    box = FaceBox(score=0.95, relative=(0.0, 0.0, 0.5, 1.0))
    crop = crop_face_bgr(frame, box)
    assert crop is not None
    assert crop.shape == (224, 224, 3)
    # Left half is red in BGR, so channel 2 stays high after the resize.
    assert crop[:, :, 2].mean() > 200
    assert crop[:, :, 0].mean() < 5
    assert _original_face_rect(0.0, 0.0, 0.5, 1.0, 200, 100) == (0, 0, 100, 100)


def test_face_crop_does_not_fall_through_when_the_top_score_clips_away() -> None:
    bad = FaceBox(score=0.99, relative=(0.5, 0.5, 0.0, 0.2))
    good = FaceBox(score=0.4, relative=(0.1, 0.1, 0.2, 0.2))
    chosen = select_crop_face([good, bad])
    assert chosen is bad
    assert face_crop_rectangle(chosen, 100, 100) is None
    # Equal scores: the first box wins, same as Python's max().
    first = FaceBox(score=0.5, relative=(0.0, 0.0, 0.1, 0.1))
    second = FaceBox(score=0.5, relative=(0.2, 0.2, 0.5, 0.5))
    assert select_crop_face([first, second]) is first


def test_ring_selection_uses_score_then_area_and_skips_empty_boxes() -> None:
    empty = FaceBox(score=0.99, relative=(0.5, 0.5, 0.0, 0.2))
    small = FaceBox(score=0.5, relative=(0.1, 0.1, 0.1, 0.1))
    large = FaceBox(score=0.5, relative=(0.1, 0.1, 0.4, 0.4))
    assert select_ring_face([empty, small, large], 100, 100) is large
    higher = FaceBox(score=0.8, relative=(0.0, 0.0, 0.05, 0.05))
    assert select_ring_face([large, higher], 100, 100) is higher


def test_model_url_is_pinned() -> None:
    assert "latest" not in MODEL_URL
    assert MODEL_URL.endswith("/float16/1/blaze_face_full_range.tflite")
    assert MODEL_URL.startswith("https://storage.googleapis.com/mediapipe-models/")
    assert len(MODEL_SHA256) == 64
    int(MODEL_SHA256, 16)


def test_local_model_override_checks_the_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad = tmp_path / "model.tflite"
    bad.write_bytes(b"not a model")
    monkeypatch.setenv("DFD_FACE_MODEL", str(bad))
    with pytest.raises(RuntimeError, match="SHA-256"):
        ensure_face_model()

    blob = b"abc"
    good = tmp_path / "good.tflite"
    good.write_bytes(blob)
    monkeypatch.setattr(
        "face_detector.MODEL_SHA256",
        hashlib.sha256(blob).hexdigest(),
    )
    monkeypatch.setenv("DFD_FACE_MODEL", str(good))
    assert ensure_face_model() == good

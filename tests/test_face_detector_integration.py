"""One real BlazeFace pass. Marked ``integration`` so the default CI job skips it.

Needs the extract extra (mediapipe), ``libegl1``, and ``libgles2``. The face is drawn with
OpenCV. It is not a photograph.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

pytestmark = pytest.mark.integration


def _drawn_face(shift: int = 0) -> np.ndarray:
    canvas = np.full((480, 640, 3), 180, np.uint8)
    cx = 320 + shift
    cv2.ellipse(canvas, (cx, 220), (90, 120), 0, 0, 360, (200, 210, 220), -1)
    cv2.circle(canvas, (cx - 35, 190), 12, (20, 20, 20), -1)
    cv2.circle(canvas, (cx + 35, 190), 12, (20, 20, 20), -1)
    cv2.ellipse(canvas, (cx, 260), (28, 12), 0, 20, 200, (40, 40, 120), -1)
    return canvas


def _write_clip(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
    assert writer.isOpened()
    for shift in range(5):
        writer.write(_drawn_face(shift))
    writer.release()


def test_full_range_detector_crops_a_drawn_face(tmp_path: Path) -> None:
    pytest.importorskip("mediapipe")
    from face_detector import (
        BlazeFaceDetector,
        crop_face_bgr,
        render_background_ring,
        select_crop_face,
        select_ring_face,
    )

    video = tmp_path / "drawn.mp4"
    _write_clip(video)
    cap = cv2.VideoCapture(str(video))
    assert cap.isOpened()
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None
    assert frame.shape == (480, 640, 3)

    with BlazeFaceDetector() as detector:
        boxes = detector.detect(frame)

    assert boxes, "BlazeFace full-range found no face in the drawn frame"
    chosen = select_crop_face(boxes)
    assert chosen is not None
    assert chosen.score >= 0.5
    assert chosen.pixels is not None
    origin_x, origin_y, width, height = chosen.pixels
    center_x = origin_x + width / 2.0
    center_y = origin_y + height / 2.0
    # The ellipse is centred at (320, 220) with radii 90 and 120.
    # Allow some slack, but the box has to sit on that face.
    assert ((center_x - 320) / 150) ** 2 + ((center_y - 220) / 180) ** 2 <= 1

    crop = crop_face_bgr(frame, chosen)
    assert crop is not None and crop.shape == (224, 224, 3)
    ring_box = select_ring_face(boxes, frame.shape[1], frame.shape[0])
    ring = None if ring_box is None else render_background_ring(frame, ring_box)
    assert ring is not None and ring.shape == (224, 224, 3)
    assert int(ring.min()) == 0
    assert int(ring.max()) > 0

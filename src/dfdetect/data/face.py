"""Face detector and the crop maths for face and background-ring extraction.

Package copy of ``legacy/src/face_detector.py``. That module stays as the
historical record; this one is what ``dfdetect extract`` runs. The notes
below are the reason the two clip formulas are not merged.

Shared face detector and the crop maths for both extractors.

The Colab run that produced the evaluated crops used ``mediapipe==0.10.14``
and ``mp.solutions.face_detection.FaceDetection(model_selection=1,
min_detection_confidence=0.5)``. ``model_selection=0`` is the short-range
BlazeFace model (about 2 m). ``model_selection=1`` is the full-range model
(about 5 m). Current MediaPipe (1.x) removed ``mp.solutions``, and
``mediapipe==0.10.14`` has no wheel for Python 3.13, so this module calls
the Tasks ``FaceDetector`` instead.

The model file is Google's full-range BlazeFace, float16 version 1, from
the official host. The URL is pinned (not ``latest``) and the bytes are
checked against ``MODEL_SHA256`` before use. The file is cached outside
the repository and is never committed. It is not the ``.tflite`` baked
into mediapipe 0.10.14 (``face_detection_full_range.tflite``). The Tasks
runtime also refuses that older file, because it has no
``NormalizationOptions`` metadata. Boxes can therefore differ from the
Colab run. The crop and ring maths below do not.

Coordinate systems
------------------
The solutions API returned a relative box: ``xmin``, ``ymin``, ``width``,
and ``height`` as fractions of the frame (slightly outside ``[0, 1]`` when
the face is cut off). The Tasks API returns an integer pixel rectangle,
``BoundingBox(origin_x, origin_y, width, height)``.

Those integers are not turned back into fractions. ``int((x / width) *
width)`` is not always ``x`` (for example ``int((13 / 720) * 720) == 12``),
so a round trip would move edges. Pixel boxes are clipped as the integer
rectangle MediaPipe already produced:

* face crop, matching ``extract_faces._safe_bbox``: clamp the origin at 0,
  then ``x2 = min(frame_width, x1 + width)``. A negative origin therefore
  shifts the far edge, which is what the old face extractor did when
  ``int(xmin * width)`` was negative.
* background ring, matching ``extract_bg_ring``: the far edge is
  ``origin + size``, then ``_clip_rect``. The old ring code used
  ``int((xmin + width) * frame_width)`` on the relative floats. That can
  be one pixel past ``int(xmin * frame_width) + int(width * frame_width)``.
  The Tasks rectangle has already dropped the fraction, so the ring edge
  is the pixel edge MediaPipe returned. Callers that still have a relative
  box (the geometry tests) go through the original ``int()`` formulas,
  including that one-pixel difference.

``relative`` wins when both representations are set. Tasks detections set
only ``pixels``.

The two clip formulas stay different on purpose. Unifying them would change
one of the evaluated crops. Both live here so they cannot drift apart in
the two scripts.
"""

from __future__ import annotations

import hashlib
import logging
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import cv2
import numpy as np

# Same thresholds as the evaluated FaceDetection() call. 0.3 is the Tasks
# FaceDetectorOptions default for non-maximum suppression; the 0.10.14 graph
# applied its own NMS inside the model file.
MIN_DETECTION_CONFIDENCE = 0.5
MIN_SUPPRESSION_THRESHOLD = 0.3

# Defaults match legacy/src/config.py. Tests lock that.
IMG_SIZE = 224
RING_SCALE = 1.6
MASK_SCALE = 1.05

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_full_range/float16/1/blaze_face_full_range.tflite"
)
MODEL_SHA256 = "3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b"
MODEL_FILENAME = "blaze_face_full_range-float16-v1.tflite"

_CACHE_DIR = Path.home() / ".cache" / "multistream-deepfake-detector"


@dataclass(frozen=True)
class FaceBox:
    """One detected face.

    ``pixels`` is ``(origin_x, origin_y, width, height)`` in Tasks pixels.
    ``relative`` is ``(xmin, ymin, width, height)`` in the solutions API's
    fractions of the frame. At least one of them is set.
    """

    score: float
    pixels: tuple[int, int, int, int] | None = None
    relative: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.pixels is None and self.relative is None:
            raise ValueError("FaceBox needs a pixel box or a relative box")


@dataclass(frozen=True)
class RingLayout:
    """Rectangles for one background-ring image, before the resize to 224.

    ``face`` and ``ring`` are ``(x1, y1, x2, y2)`` in the frame. ``mask`` is
    ``(x1, y1, x2, y2)`` inside the ring crop, or ``None`` when the blacked-out
    face does not overlap that crop.
    """

    face: tuple[int, int, int, int]
    ring: tuple[int, int, int, int]
    mask: tuple[int, int, int, int] | None


class FaceFinder(Protocol):
    """Anything the extractors can ask for faces. Tests pass a fake."""

    def detect(self, frame_bgr: np.ndarray) -> list[FaceBox]:
        """Return faces in a BGR frame. An empty list means no face."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_model_hash(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Face model not found: {path}")
    digest = _sha256_file(path)
    if digest != MODEL_SHA256:
        raise RuntimeError(
            f"Face model SHA-256 mismatch for {path.name}: got {digest}, "
            f"expected {MODEL_SHA256}. The pinned file is {MODEL_URL}"
        )


def _download(url: str, dest: Path) -> None:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "multistream-deepfake-detector"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response, dest.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not download the face model from {url}: {exc}") from exc


def ensure_face_model() -> Path:
    """Return the pinned BlazeFace file, downloading it on the first call.

    ``DFD_FACE_MODEL`` points at a local copy. That file is still checked
    against ``MODEL_SHA256``. A cached download with the wrong hash is
    deleted and fetched again.
    """
    override = os.environ.get("DFD_FACE_MODEL", "").strip()
    if override:
        path = Path(override).expanduser()
        _require_model_hash(path)
        return path

    path = _CACHE_DIR / MODEL_FILENAME
    if path.is_file():
        try:
            _require_model_hash(path)
            return path
        except RuntimeError:
            logging.warning("Cached face model failed the SHA-256 check; downloading again.")
            path.unlink()

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    try:
        logging.info("Downloading BlazeFace full-range model from %s", MODEL_URL)
        _download(MODEL_URL, partial)
        _require_model_hash(partial)
        os.replace(partial, path)
    finally:
        if partial.exists():
            partial.unlink()
    return path


def _clip_rect(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int] | None:
    """``extract_bg_ring._clip_rect``, unchanged."""
    x1 = max(0, min(x1, frame_w - 1))
    y1 = max(0, min(y1, frame_h - 1))
    x2 = max(1, min(x2, frame_w))
    y2 = max(1, min(y2, frame_h))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _ring_edges(
    box: FaceBox,
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int]:
    """Unclipped ring-face edges.

    Relative boxes use ``int((xmin + width) * frame_w)`` for the far edge,
    which is the old ring extractor. Pixel boxes use ``origin + size``.
    """
    if box.relative is not None:
        xmin, ymin, bw, bh = box.relative
        return (
            int(xmin * frame_w),
            int(ymin * frame_h),
            int((xmin + bw) * frame_w),
            int((ymin + bh) * frame_h),
        )
    origin_x, origin_y, bw, bh = box.pixels  # type: ignore[misc]
    return int(origin_x), int(origin_y), int(origin_x) + int(bw), int(origin_y) + int(bh)


def face_crop_rectangle(
    box: FaceBox,
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int] | None:
    """Pixel crop rectangle used by the face extractor.

    This is ``extract_faces._safe_bbox``. For a relative box, width and
    height are truncated separately, the origin is clamped to 0, and the
    far edge is ``origin + size`` after that clamp. For a Tasks pixel box
    the same clamp is applied to ``origin_x`` and ``width``.
    """
    if frame_w <= 0 or frame_h <= 0:
        return None
    if box.relative is not None:
        xmin, ymin, bw, bh = box.relative
        x1 = int(xmin * frame_w)
        y1 = int(ymin * frame_h)
        width = int(bw * frame_w)
        height = int(bh * frame_h)
    else:
        origin_x, origin_y, width, height = box.pixels  # type: ignore[misc]
        x1 = int(origin_x)
        y1 = int(origin_y)
        width = int(width)
        height = int(height)
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame_w, x1 + width)
    y2 = min(frame_h, y1 + height)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def ring_face_rectangle(
    box: FaceBox,
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int] | None:
    """Clipped face rectangle used to build the background ring."""
    if frame_w <= 0 or frame_h <= 0:
        return None
    x1, y1, x2, y2 = _ring_edges(box, frame_w, frame_h)
    return _clip_rect(x1, y1, x2, y2, frame_w, frame_h)


def ring_layout(
    box: FaceBox,
    frame_w: int,
    frame_h: int,
    ring_scale: float = RING_SCALE,
    mask_scale: float = MASK_SCALE,
) -> RingLayout | None:
    """Ring crop and the blacked-out face, in the original integer maths.

    The ring side is ``ring_scale`` (1.6) times the longer face side. The
    black rectangle is ``mask_scale`` (1.05) times the face box, centred on
    the face, then clipped to the ring crop.
    """
    face = ring_face_rectangle(box, frame_w, frame_h)
    if face is None:
        return None
    fx1, fy1, fx2, fy2 = face
    fw = fx2 - fx1
    fh = fy2 - fy1
    if fw <= 0 or fh <= 0:
        return None

    fcx = (fx1 + fx2) / 2.0
    fcy = (fy1 + fy2) / 2.0
    ring_side = int(round(ring_scale * max(fw, fh)))
    ring_side = max(ring_side, 2)
    rx1 = int(round(fcx - ring_side / 2.0))
    ry1 = int(round(fcy - ring_side / 2.0))
    ring = _clip_rect(rx1, ry1, rx1 + ring_side, ry1 + ring_side, frame_w, frame_h)
    if ring is None:
        return None
    rx1, ry1, rx2, ry2 = ring

    mask_w = int(round(fw * mask_scale))
    mask_h = int(round(fh * mask_scale))
    mx1 = int(round(fcx - mask_w / 2.0)) - rx1
    my1 = int(round(fcy - mask_h / 2.0)) - ry1
    mx2 = mx1 + mask_w
    my2 = my1 + mask_h
    ring_h = ry2 - ry1
    ring_w = rx2 - rx1
    mx1 = max(0, min(mx1, ring_w - 1))
    my1 = max(0, min(my1, ring_h - 1))
    mx2 = max(1, min(mx2, ring_w))
    my2 = max(1, min(my2, ring_h))
    mask = (mx1, my1, mx2, my2) if mx2 > mx1 and my2 > my1 else None
    return RingLayout(face=face, ring=ring, mask=mask)


def _selection_area(box: FaceBox) -> float:
    """Area used only to break score ties, matching the ring extractor."""
    if box.relative is not None:
        _, _, bw, bh = box.relative
        return max(float(bw), 0.0) * max(float(bh), 0.0)
    _, _, bw, bh = box.pixels  # type: ignore[misc]
    return float(max(int(bw), 0) * max(int(bh), 0))


def select_crop_face(boxes: Sequence[FaceBox]) -> FaceBox | None:
    """Highest score. Ties keep the first box.

    The face extractor did not skip a winning box that later clips to
    nothing, and it did not fall through to the next face. Callers still
    have to run ``face_crop_rectangle``.
    """
    if not boxes:
        return None
    return max(boxes, key=lambda box: box.score)


def select_ring_face(
    boxes: Sequence[FaceBox],
    frame_w: int,
    frame_h: int,
) -> FaceBox | None:
    """Highest ``(score, area)`` among boxes that survive ring clipping."""
    best_key: tuple[float, float] | None = None
    best: FaceBox | None = None
    for box in boxes:
        if ring_face_rectangle(box, frame_w, frame_h) is None:
            continue
        key = (box.score, _selection_area(box))
        if best_key is None or key > best_key:
            best_key = key
            best = box
    return best


def crop_face_bgr(
    frame_bgr: np.ndarray,
    box: FaceBox,
    img_size: int = IMG_SIZE,
) -> np.ndarray | None:
    """224x224 BGR face crop. ``None`` when the box clips away."""
    frame_h, frame_w = frame_bgr.shape[:2]
    rect = face_crop_rectangle(box, frame_w, frame_h)
    if rect is None:
        return None
    x1, y1, x2, y2 = rect
    face = frame_bgr[y1:y2, x1:x2]
    if face.size == 0:
        return None
    return cv2.resize(face, (img_size, img_size), interpolation=cv2.INTER_AREA)


def render_background_ring(
    frame_bgr: np.ndarray,
    box: FaceBox,
    img_size: int = IMG_SIZE,
    ring_scale: float = RING_SCALE,
    mask_scale: float = MASK_SCALE,
) -> np.ndarray | None:
    """224x224 RGB ring with the face painted black. ``None`` when no ring.

    The channel order matches the old ``make_bg_ring_from_frame`` return
    value. Callers that write JPEG convert back to BGR.
    """
    frame_h, frame_w = frame_bgr.shape[:2]
    layout = ring_layout(box, frame_w, frame_h, ring_scale=ring_scale, mask_scale=mask_scale)
    if layout is None:
        return None
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rx1, ry1, rx2, ry2 = layout.ring
    ring = frame_rgb[ry1:ry2, rx1:rx2].copy()
    if ring.size == 0:
        return None
    if layout.mask is not None:
        mx1, my1, mx2, my2 = layout.mask
        ring[my1:my2, mx1:mx2] = 0
    return cv2.resize(ring, (img_size, img_size), interpolation=cv2.INTER_AREA)


class BlazeFaceDetector:
    """Tasks FaceDetector on the pinned full-range BlazeFace model.

    Each call to ``detect`` is one still image, same as
    ``FaceDetection.process``. Video mode is not used: it tracks across
    frames and would move the boxes relative to the per-frame Colab graph.
    ``detect`` expects a BGR frame, as OpenCV returns it.
    """

    def __init__(self, model_path: str | Path | None = None) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python.core import base_options as base_options_module
        from mediapipe.tasks.python.vision import FaceDetector, FaceDetectorOptions
        from mediapipe.tasks.python.vision.core import (
            vision_task_running_mode as running_mode_module,
        )

        if model_path is None:
            resolved = ensure_face_model()
        else:
            resolved = Path(model_path).expanduser()
            _require_model_hash(resolved)

        options = FaceDetectorOptions(
            base_options=base_options_module.BaseOptions(model_asset_path=os.fspath(resolved)),
            running_mode=running_mode_module.VisionTaskRunningMode.IMAGE,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_suppression_threshold=MIN_SUPPRESSION_THRESHOLD,
        )
        self._mp = mp
        self._detector = FaceDetector.create_from_options(options)
        self._closed = False
        logging.info("BlazeFace full-range detector ready (%s)", resolved.name)

    def detect(self, frame_bgr: np.ndarray) -> list[FaceBox]:
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("expected an HxWx3 BGR frame")
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect(image)
        boxes: list[FaceBox] = []
        for detection in result.detections:
            categories = detection.categories
            score = float(categories[0].score) if categories else 0.0
            if score < MIN_DETECTION_CONFIDENCE:
                continue
            bb = detection.bounding_box
            boxes.append(
                FaceBox(
                    score=score,
                    pixels=(
                        int(bb.origin_x),
                        int(bb.origin_y),
                        int(bb.width),
                        int(bb.height),
                    ),
                )
            )
        return boxes

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._detector.close()

    def __enter__(self) -> BlazeFaceDetector:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

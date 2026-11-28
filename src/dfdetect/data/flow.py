"""Optical-flow magnitude images, matching ``legacy/src/extract_temporal.py``.

Farneback parameters are the ones that extractor used. The first sampled
frame has no previous frame, so it is not written. Later frames are named
``{video}_{sampled_index:06d}.jpg``, and ``sampled_index`` counts sampled
frames rather than saved files, so the first magnitude image is ``_000001``.
"""

from __future__ import annotations

import numpy as np


def flow_magnitude(prev_gray: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """uint8 magnitude image in ``[0, 255]`` for one pair of grayscale frames."""
    import cv2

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
    return mag_norm.astype("uint8")

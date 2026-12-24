"""Normalize a detected ball circle to a fixed square image."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

@dataclass(frozen=True)
class BallCircle:
    center_xy: tuple[float, float]
    radius_px: float


@dataclass(frozen=True)
class StandardizedBallROI:
    """A fixed-size ball image and its source-to-output affine geometry."""

    image: np.ndarray
    circle: BallCircle
    source_to_output_affine: np.ndarray


def circle_from_roi_metadata(
    metadata_path: Path,
    image_shape: tuple[int, ...],
) -> BallCircle | None:
    """Read legacy full-frame circle fields and express them in ROI pixels."""
    if not metadata_path.is_file():
        return None
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        full_center = payload["ball_center_xy"]
        radius = float(payload["ball_radius_px"])
        x0, y0, _, _ = map(float, payload["roi_bbox_xyxy"])
        center = (float(full_center[0]) - x0, float(full_center[1]) - y0)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    height, width = image_shape[:2]
    if (
        radius <= 0
        or not np.isfinite([center[0], center[1], radius]).all()
        or center[0] < -width
        or center[0] > 2 * width
        or center[1] < -height
        or center[1] > 2 * height
    ):
        return None
    return BallCircle(center, radius)


def standardize_ball_roi(
    image_bgr: np.ndarray,
    circle: BallCircle,
    output_size: int = 60,
    padding: float = 1.05,
) -> StandardizedBallROI:
    """Center and scale a ball ROI to a fixed square detector image.

    Returns the standardized BGR image, transformed circle, and source-to-output affine.
    """
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("image_bgr must have shape (H,W,3)")
    if output_size <= 0:
        raise ValueError("output_size must be positive")
    if circle.radius_px <= 0 or padding < 1.0:
        raise ValueError("circle radius must be positive and padding must be >= 1")

    destination_center = (output_size - 1.0) / 2.0
    scale = destination_center / (circle.radius_px * padding)
    matrix = np.array(
        [
            [scale, 0.0, destination_center - scale * circle.center_xy[0]],
            [0.0, scale, destination_center - scale * circle.center_xy[1]],
        ],
        dtype=np.float64,
    )
    normalized = cv2.warpAffine(
        image_bgr,
        matrix,
        (output_size, output_size),
        flags=cv2.INTER_AREA,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    normalized_circle = BallCircle(
        (destination_center, destination_center),
        float(circle.radius_px * scale),
    )
    return StandardizedBallROI(normalized, normalized_circle, matrix)


__all__ = [
    "BallCircle",
    "StandardizedBallROI",
    "circle_from_roi_metadata",
    "standardize_ball_roi",
]

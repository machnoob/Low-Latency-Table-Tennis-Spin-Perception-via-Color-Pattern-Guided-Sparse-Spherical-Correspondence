"""Inference filtering and visualization for Pattern Dot center predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from utils.module.instance_segmentation.center_detector import PatternDotInferenceOutput


def valid_centers_for_matching(prediction: PatternDotInferenceOutput | dict[str, Any], score_threshold: float = 0.50) -> dict[str, Any]:
    """Return high-confidence valid predictions for geometric matching."""
    values = prediction.as_dict() if isinstance(prediction, PatternDotInferenceOutput) else prediction
    states = np.asarray(values["states"])
    scores = np.asarray(values["scores"], dtype=np.float32)
    keep = (states == "valid") & (scores > float(score_threshold))
    return {key: np.asarray(value)[keep] for key, value in values.items()}


def draw_center_predictions(
    image_bgr: np.ndarray,
    prediction: PatternDotInferenceOutput | dict[str, Any],
    ball_geometry: dict[str, Any] | None = None,
    scale: int = 8,
) -> np.ndarray:
    """Draw the ball boundary and valid center predictions."""
    if image_bgr.shape[:2] != (60, 60):
        raise ValueError(f"Expected 60x60 ROI, got {image_bgr.shape[:2]}")
    values = prediction.as_dict() if isinstance(prediction, PatternDotInferenceOutput) else prediction
    canvas = cv2.resize(image_bgr, (60 * scale, 60 * scale), interpolation=cv2.INTER_NEAREST)
    if ball_geometry is not None:
        center = tuple(int(round(value * scale)) for value in ball_geometry["roi_ball_center_xy"])
        radius = int(round(float(ball_geometry["roi_ball_radius_px"]) * scale))
        cv2.circle(canvas, center, radius, (255, 180, 0), 1)
        cv2.drawMarker(canvas, center, (255, 180, 0), cv2.MARKER_CROSS, 9, 1)
    # Color IDs: black, pink, yellow, green.
    colors = ((20, 20, 20), (203, 105, 255), (0, 220, 255), (80, 200, 50))
    for center, color_id, state, score in zip(
        values["centers"], values["colors"], values["states"], values["scores"],
    ):
        point = tuple(int(round(float(value) * scale)) for value in center)
        marker_color = (150, 150, 150) if state == "uncertain" else colors[int(color_id)]
        cv2.circle(canvas, point, max(3, scale // 2), marker_color, 2 if state == "uncertain" else -1)
        cv2.putText(canvas, f"{state[0]}:{float(score):.2f}", (point[0] + 3, point[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def save_center_visualization(image_bgr: np.ndarray, prediction: PatternDotInferenceOutput | dict[str, Any], output_path: str | Path, ball_geometry: dict[str, Any] | None = None) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = draw_center_predictions(image_bgr, prediction, ball_geometry)
    if not cv2.imwrite(str(output_path), rendered):
        raise IOError(f"Could not write center visualization: {output_path}")


__all__ = ["draw_center_predictions", "save_center_visualization", "valid_centers_for_matching"]

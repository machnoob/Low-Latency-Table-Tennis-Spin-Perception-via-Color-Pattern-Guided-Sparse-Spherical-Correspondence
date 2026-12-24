"""Geometric template projection shared by pose diagnostics."""

from __future__ import annotations

import numpy as np


def project_template_orthographic(
    template_points: np.ndarray,
    rotation_matrix: np.ndarray,
    center_xy: tuple[float, float],
    radius_px: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate unit-sphere points and orthographically project visible points."""
    points = np.asarray(template_points, dtype=np.float64)
    rotation = np.asarray(rotation_matrix, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or rotation.shape != (3, 3):
        raise ValueError("Expected template points (N,3) and a rotation matrix (3,3)")
    if radius_px <= 0 or not np.all(np.isfinite(points)) or not np.all(np.isfinite(rotation)):
        raise ValueError("Projection inputs must be finite and radius positive")
    rotated = points @ rotation.T
    projected = np.column_stack((
        float(center_xy[0]) + radius_px * rotated[:, 0],
        float(center_xy[1]) - radius_px * rotated[:, 1],
    ))
    return projected, rotated[:, 2] >= 0.2, rotated

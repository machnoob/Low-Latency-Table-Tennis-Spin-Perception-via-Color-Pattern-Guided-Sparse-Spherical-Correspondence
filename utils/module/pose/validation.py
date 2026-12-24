"""Rotation validity checks."""

from __future__ import annotations

import numpy as np


def validate_rotation_matrix(rotation: np.ndarray, tolerance: float = 1e-5) -> tuple[bool, str]:
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        return False, "rotation matrix is not a finite 3x3 array"
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=tolerance):
        return False, "rotation matrix is not orthonormal"
    determinant = np.linalg.det(matrix)
    if not np.isclose(determinant, 1.0, atol=tolerance):
        return False, f"rotation determinant is {determinant:.6g}, expected +1"
    return True, ""

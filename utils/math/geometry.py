"""Geometry helpers."""

from __future__ import annotations

import numpy as np


def normalize_vectors(points: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize ``(N,3)`` vectors and return unit directions."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N,3), got {points.shape}")
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    if np.any(norms <= eps):
        raise ValueError("points contains a zero vector")
    return points / norms


def pairwise_geodesic_distance(points: np.ndarray) -> np.ndarray:
    """Return the ``(N,N)`` great-circle distance matrix of unit 3-D directions."""
    distances = np.arccos(np.clip(points @ points.T, -1.0, 1.0))
    # Re-normalizing serialized unit vectors can leave a diagonal value around
    # 1e-8 through floating-point roundoff; self-distance is exactly zero.
    np.fill_diagonal(distances, 0.0)
    return distances

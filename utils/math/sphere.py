"""Image-to-sphere projection functions."""

from __future__ import annotations

import numpy as np


def keypoints_to_unit_sphere(
    keypoints_xy: np.ndarray,
    center_xy: tuple[float, float],
    radius_px: float,
    outside_tolerance: float = 0.03,
    reject_outside: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift 2-D ball-image points to the visible unit hemisphere.

    Returns ``(K,3)`` unit vectors and a boolean mask for points inside the ball.
    """
    points = np.asarray(keypoints_xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"keypoints_xy must have shape (K,2), got {points.shape}")
    if not np.isfinite(radius_px) or radius_px <= 0:
        raise ValueError("radius_px must be positive and finite")
    if outside_tolerance < 0:
        raise ValueError("outside_tolerance must be non-negative")
    x = (points[:, 0] - float(center_xy[0])) / radius_px
    y = -(points[:, 1] - float(center_xy[1])) / radius_px
    rho2 = x * x + y * y
    valid = np.isfinite(rho2) & (rho2 <= 1.0 + outside_tolerance)
    if not reject_outside:
        valid = np.isfinite(rho2)
    xy_norm = np.sqrt(np.maximum(rho2, 1.0))
    outside = rho2 > 1.0
    x = np.where(outside, x / xy_norm, x)
    y = np.where(outside, y / xy_norm, y)
    z = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(rho2, 1.0)))
    sphere = np.column_stack([x, y, z])
    norms = np.linalg.norm(sphere, axis=1, keepdims=True)
    sphere = sphere / np.maximum(norms, 1e-12)
    sphere[~valid] = np.nan
    return sphere, valid


def keypoints_to_unit_sphere_ray_intersection(
    keypoints_xy: np.ndarray,
    camera_matrix: np.ndarray,
    sphere_center_camera: np.ndarray,
    sphere_radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect camera rays with a known metric sphere, taking the near root."""
    points = np.asarray(keypoints_xy, dtype=np.float64)
    k = np.asarray(camera_matrix, dtype=np.float64)
    center = np.asarray(sphere_center_camera, dtype=np.float64).reshape(3)
    if points.ndim != 2 or points.shape[1] != 2 or k.shape != (3, 3):
        raise ValueError("Expected keypoints (K,2) and camera_matrix (3,3)")
    if sphere_radius <= 0 or np.linalg.det(k) == 0:
        raise ValueError("sphere_radius must be positive and camera_matrix invertible")
    homogeneous = np.column_stack([points, np.ones(len(points))])
    rays = (np.linalg.inv(k) @ homogeneous.T).T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    b = -2.0 * (rays @ center)
    c = float(center @ center - sphere_radius**2)
    disc = b * b - 4.0 * c
    valid = disc >= 0
    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
    t0, t1 = (-b - sqrt_disc) / 2.0, (-b + sqrt_disc) / 2.0
    t = np.where((t0 > 0) | (t1 <= 0), t0, t1)
    valid &= t > 0
    hits = t[:, None] * rays
    unit = (hits - center) / sphere_radius
    unit /= np.maximum(np.linalg.norm(unit, axis=1, keepdims=True), 1e-12)
    unit[~valid] = np.nan
    return unit, valid

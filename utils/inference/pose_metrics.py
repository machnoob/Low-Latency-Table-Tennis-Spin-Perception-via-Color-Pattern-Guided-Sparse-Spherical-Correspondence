"""Common group-level pose quality metrics for matcher comparisons."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from utils.inference.types import AngularVelocityEstimate, ProcessedFrame


POSE_METRIC_DEFINITIONS = {
    "reprojection_geodesic_error_deg": (
        "mean spherical angular residual between matched observations and the template rotated by the frame pose"
    ),
    "pose_trajectory_error_deg": (
        "SO(3) geodesic residual of a valid frame pose to the group fitted constant-angular-velocity trajectory; not absolute pose-GT error"
    ),
    "pose_continuity_error_deg": (
        "SO(3) residual between an adjacent observed pose increment and the corresponding fitted trajectory increment"
    ),
}


def _rotation_matrix(record: ProcessedFrame) -> np.ndarray | None:
    if not bool(record.result.get("valid", False)):
        return None
    matrix = np.asarray(record.result.get("rotation_matrix"), dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        return None
    return matrix


def _statistics(values: list[float], prefix: str) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    return {
        f"{prefix}_count": int(array.size),
        f"mean_{prefix}_deg": None if not array.size else float(array.mean()),
        f"std_{prefix}_deg": None if not array.size else float(array.std()),
        f"max_{prefix}_deg": None if not array.size else float(array.max()),
    }


def compute_group_pose_metrics(
    records: list[ProcessedFrame],
    estimate: AngularVelocityEstimate,
) -> dict[str, Any]:
    """Measure spherical reprojection and fitted-trajectory pose consistency.

    Absolute orientation ground truth is unavailable in the fixed-motor data.
    Consequently, ``pose_trajectory_error`` is the SO(3) geodesic residual of
    each valid frame pose to the group's fitted constant-angular-velocity
    trajectory. ``pose_continuity_error`` is the SO(3) residual between an
    adjacent observed rotation increment and the corresponding fitted
    increment. Only genuinely adjacent records with two valid poses are used.
    """
    reprojection = []
    matrices: list[np.ndarray | None] = []
    for record in records:
        matrix = _rotation_matrix(record)
        matrices.append(matrix)
        residual = record.result.get("geodesic_residual_deg")
        if matrix is not None and residual is not None:
            value = float(residual)
            if np.isfinite(value):
                reprojection.append(value)

    trajectory_errors: list[float] = []
    continuity_errors: list[float] = []
    omega = estimate.angular_velocity_camera_rad_s
    reference_matrix = estimate.reference_rotation_matrix
    reference_time = estimate.reference_time_s
    if omega is not None and reference_matrix is not None and reference_time is not None:
        omega = np.asarray(omega, dtype=np.float64)
        reference = Rotation.from_matrix(np.asarray(reference_matrix, dtype=np.float64))
        for record, matrix in zip(records, matrices):
            if matrix is None:
                continue
            delta_t = float(record.timed.elapsed_s) - float(reference_time)
            fitted = Rotation.from_rotvec(omega * delta_t) * reference
            actual = Rotation.from_matrix(matrix)
            trajectory_errors.append(float(np.degrees((actual * fitted.inv()).magnitude())))

        for index in range(len(records) - 1):
            first, second = matrices[index], matrices[index + 1]
            if first is None or second is None:
                continue
            delta_t = float(records[index + 1].timed.elapsed_s) - float(records[index].timed.elapsed_s)
            if delta_t <= 0.0:
                continue
            observed_increment = Rotation.from_matrix(second) * Rotation.from_matrix(first).inv()
            fitted_increment = Rotation.from_rotvec(omega * delta_t)
            continuity_errors.append(float(np.degrees(
                (observed_increment * fitted_increment.inv()).magnitude()
            )))

    output: dict[str, Any] = {}
    output.update(_statistics(reprojection, "reprojection_geodesic_error"))
    output.update(_statistics(trajectory_errors, "pose_trajectory_error"))
    output.update(_statistics(continuity_errors, "pose_continuity_error"))
    return output


__all__ = ["POSE_METRIC_DEFINITIONS", "compute_group_pose_metrics"]

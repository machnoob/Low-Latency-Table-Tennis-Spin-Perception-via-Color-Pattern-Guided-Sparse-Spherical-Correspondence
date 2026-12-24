"""Video-inference diagnostic rendering helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/method_matplotlib")

import cv2
import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from utils.visualization.projection import project_template_orthographic
from .angular_velocity import _parse_rotation_matrix
from .types import AngularVelocityEstimate, ProcessedFrame

def _draw_plus(image: np.ndarray, point_xy: np.ndarray | tuple[float, float], color: tuple[int, int, int], size: int = 3) -> None:
    """Draw a thin, compact anti-aliased plus without obscuring a dot mask."""

    x, y = map(int, map(round, point_xy))
    cv2.line(image, (x - size, y), (x + size, y), color, 1, cv2.LINE_AA)
    cv2.line(image, (x, y - size), (x, y + size), color, 1, cv2.LINE_AA)


def _result_ball_geometry(result: dict[str, Any]) -> tuple[tuple[float, float], float] | None:
    """Extract a valid full-image ball center and radius from an inference result."""

    geometry = result.get("ball_geometry")
    if not isinstance(geometry, dict):
        return None
    center = np.asarray(geometry.get("center_xy_full"), dtype=np.float64)
    radius = float(geometry.get("radius_px_full", 0.0))
    if center.shape != (2,) or radius <= 0.0 or not np.all(np.isfinite(center)):
        return None
    return (float(center[0]), float(center[1])), radius


def save_angular_velocity_figure(
    estimate: AngularVelocityEstimate,
    path: Path,
    expected_rps: float | None,
    plane_residual_threshold: float,
    records: list[ProcessedFrame] | None = None,
) -> None:
    """Visualize phase unwrapping, instantaneous rate, and RANSAC residuals."""

    figure, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=False, constrained_layout=True)
    if not estimate.valid_times_s.size or not estimate.inlier_times_s.size:
        for axis in axes:
            axis.axis("off")
        axes[1].text(0.5, 0.5, estimate.invalid_reason or "No angular-velocity estimate", ha="center", va="center", fontsize=14)
        figure.savefig(path, dpi=150)
        plt.close(figure)
        return

    axes[0].scatter(estimate.inlier_times_s, estimate.wrapped_phase_rad, s=14, color="0.65", label="wrapped phase")
    axes[0].plot(estimate.inlier_times_s, estimate.unwrapped_phase_rad, color="tab:blue", marker=".", label="unwrapped phase")
    axes[0].plot(estimate.inlier_times_s, estimate.fitted_phase_rad, color="tab:red", linewidth=2, label="linear fit")
    axes[0].set_ylabel("phase [rad]")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="best")

    if len(estimate.inlier_times_s) > 1:
        local_times = (estimate.inlier_times_s[1:] + estimate.inlier_times_s[:-1]) / 2.0
        instantaneous = np.diff(estimate.unwrapped_phase_rad) / np.diff(estimate.inlier_times_s)
        axes[1].plot(local_times, instantaneous / (2.0 * np.pi), ".", color="tab:blue", alpha=0.65, label="phase difference")
    rate_rps = abs(float(estimate.phase_slope_rad_s or 0.0)) / (2.0 * np.pi)
    axes[1].axhline(rate_rps, color="tab:red", linewidth=2, label=f"fit = {rate_rps:.3f} r/s")
    if expected_rps is not None:
        axes[1].axhline(expected_rps, color="tab:green", linestyle="--", label=f"capture label = {expected_rps:.3f} r/s")
    axes[1].set_ylabel("angular rate [r/s]")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="best")

    inlier_mask = np.isin(estimate.valid_record_positions, estimate.inlier_record_positions)
    axes[2].scatter(estimate.valid_times_s[~inlier_mask], estimate.plane_residuals[~inlier_mask], color="0.65", s=14, label="RANSAC outlier")
    axes[2].scatter(estimate.valid_times_s[inlier_mask], estimate.plane_residuals[inlier_mask], color="tab:green", s=14, label="RANSAC inlier")
    if records is not None:
        for record_position, elapsed_s, residual in zip(
            estimate.valid_record_positions, estimate.valid_times_s, estimate.plane_residuals,
        ):
            record = records[int(record_position)]
            label = f"{int(record_position)}:{Path(record.timed.image_name).stem}"
            axes[2].annotate(label, (elapsed_s, residual), xytext=(3, 3), textcoords="offset points", fontsize=5)
    axes[2].axhline(plane_residual_threshold, color="tab:red", linestyle="--", label="plane threshold")
    axes[2].set_xlabel("elapsed time [s]")
    axes[2].set_ylabel("quaternion plane residual")
    axes[2].set_title("Labels are group-position:PNG timestamp; full status is in frame_fit_report.json", fontsize=8)
    axes[2].grid(alpha=0.25)
    axes[2].legend(loc="best")
    title = f"QuateRA phase regression: R²={estimate.phase_r_squared:.4f}, inliers={len(estimate.inlier_record_positions)}/{len(estimate.valid_record_positions)}"
    if estimate.invalid_reason:
        title += f" — {estimate.invalid_reason}"
    figure.suptitle(title)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_pose_comparison_video(
    records: list[ProcessedFrame],
    estimate: AngularVelocityEstimate,
    template_points: np.ndarray,
    path: Path,
    frame_rate_hz: float,
) -> None:
    """Render estimated red and motion-predicted white template projections.

    Black pluses are retained Pattern Dot center observations. This is the video
    equivalent of the historical debug display, but it hides rear template
    points using the same visibility test as single-frame inference.
    """

    if not estimate.valid or estimate.reference_rotation_matrix is None:
        return
    first_image = None
    for record in records:
        image_path = record.render_image_path
        if image_path is not None:
            first_image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if first_image is not None:
            break
    if first_image is None:
        LOGGER.warning("Skipping pose comparison video because no renderable frames are available")
        return
    height, width = first_image.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), max(frame_rate_hz, 1.0), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {path}")
    reference_rotation = Rotation.from_matrix(estimate.reference_rotation_matrix)
    omega_camera = np.asarray(estimate.angular_velocity_camera_rad_s, dtype=np.float64)
    inlier_positions = set(map(int, estimate.inlier_record_positions))
    try:
        for position, record in enumerate(records):
            image_path = record.render_image_path
            if image_path is None:
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (height, width):
                LOGGER.warning("Skipping unrenderable frame %s", image_path)
                continue
            geometry = _result_ball_geometry(record.result)
            if geometry is None:
                writer.write(image)
                continue
            center, radius = geometry
            for point in record.result.get("detector_keypoints", []):
                if isinstance(point, dict) and "u" in point and "v" in point:
                    _draw_plus(image, (float(point["u"]), float(point["v"])), (0, 0, 0))
            actual_rotation = _parse_rotation_matrix(record.result)
            if actual_rotation is not None:
                actual_points, actual_visible, _ = project_template_orthographic(template_points, actual_rotation, center, radius)
                for point in actual_points[actual_visible]:
                    _draw_plus(image, point, (0, 0, 255))
            delta_time = record.timed.elapsed_s - float(estimate.reference_time_s)
            predicted_rotation = (Rotation.from_rotvec(omega_camera * delta_time) * reference_rotation).as_matrix()
            predicted_points, predicted_visible, _ = project_template_orthographic(template_points, predicted_rotation, center, radius)
            for point in predicted_points[predicted_visible]:
                _draw_plus(image, point, (255, 255, 255))
            center_int = tuple(map(int, map(round, center)))
            cv2.circle(image, center_int, max(4, round(radius * 0.04)), (0, 0, 0), 3, cv2.LINE_AA)
            cv2.circle(image, center_int, max(4, round(radius * 0.04)), (255, 255, 255), 2, cv2.LINE_AA)
            status = "inlier" if position in inlier_positions else "outlier/invalid"
            lines = [
                "black +: detected | red +: frame pose | white +: constant-spin prediction",
                f"frame={record.timed.frame_index}  t={record.timed.elapsed_s:.6f}s  {status}",
            ]
            for line_index, line in enumerate(lines):
                y = 28 + 27 * line_index
                cv2.putText(image, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(image, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
            writer.write(image)
    finally:
        writer.release()


def save_group_pose_debug_grid(
    records: list[ProcessedFrame],
    estimate: AngularVelocityEstimate,
    template_points: np.ndarray,
    path: Path,
) -> None:
    """Save all frames of one timestamp-continuous group for qualitative review.

    Red pluses are the template under each frame's independently estimated
    rotation. White pluses use the fitted angular velocity, reference rotation,
    and each frame timestamp. Invalid single-frame poses remain visible without
    red/white projections, making failures apparent instead of silently hidden.
    """
    selected = [record for record in records if record.render_image_path is not None]
    if not selected:
        LOGGER.warning("Skipping group pose debug grid because no renderable frames are available")
        return
    columns = 5
    rows = int(np.ceil(len(selected) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(3.4 * columns, 3.4 * rows), constrained_layout=True)
    axes = np.asarray(axes).reshape(-1)
    reference_rotation = (
        Rotation.from_matrix(estimate.reference_rotation_matrix)
        if estimate.valid and estimate.reference_rotation_matrix is not None
        else None
    )
    omega = None if estimate.angular_velocity_camera_rad_s is None else np.asarray(estimate.angular_velocity_camera_rad_s, dtype=np.float64)
    for axis, record in zip(axes, selected):
        image = cv2.imread(str(record.render_image_path), cv2.IMREAD_COLOR)
        if image is None:
            axis.axis("off")
            continue
        geometry = _result_ball_geometry(record.result)
        rotation = _parse_rotation_matrix(record.result)
        if geometry is not None and rotation is not None:
            center, radius = geometry
            for point in record.result.get("detector_keypoints", []):
                if isinstance(point, dict) and "u" in point and "v" in point:
                    _draw_plus(image, (float(point["u"]), float(point["v"])), (0, 0, 0), size=3)
            actual_points, actual_visible, _ = project_template_orthographic(template_points, rotation, center, radius)
            for point in actual_points[actual_visible]:
                _draw_plus(image, point, (0, 0, 255), size=3)
            if reference_rotation is not None and omega is not None and estimate.reference_time_s is not None:
                delta_t = record.timed.elapsed_s - float(estimate.reference_time_s)
                predicted_rotation = (Rotation.from_rotvec(omega * delta_t) * reference_rotation).as_matrix()
                predicted_points, predicted_visible, _ = project_template_orthographic(template_points, predicted_rotation, center, radius)
                for point in predicted_points[predicted_visible]:
                    _draw_plus(image, point, (255, 255, 255), size=3)
        axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), interpolation="nearest")
        axis.set_title(f"f={record.timed.frame_index}, t={record.timed.elapsed_s:.3f}s", fontsize=9)
        axis.axis("off")
    for axis in axes[len(selected):]:
        axis.axis("off")
    velocity_status = "available" if reference_rotation is not None else "unavailable"
    reference_text = (
        f"ref=f{estimate.reference_record_position}, "
        f"trajectory={estimate.reference_trajectory_error_deg:.2f}°, "
        f"reprojection={estimate.reference_reprojection_error_deg:.2f}°"
        if estimate.reference_record_position is not None
        and estimate.reference_trajectory_error_deg is not None
        and estimate.reference_reprojection_error_deg is not None
        else "reference unavailable"
    )
    figure.suptitle(
        f"Continuous Color-State Dot Detector group ({len(selected)} frames) — "
        f"black: instances, red: single-frame pose, white: angular-velocity prediction ({velocity_status})\n{reference_text}",
        fontsize=12,
    )
    figure.savefig(path, dpi=180)
    plt.close(figure)


_INSTANCE_COLORS_BGR = np.asarray(
    [[20, 20, 20], [203, 105, 255], [0, 220, 255], [80, 200, 50]],
    dtype=np.uint8,
)

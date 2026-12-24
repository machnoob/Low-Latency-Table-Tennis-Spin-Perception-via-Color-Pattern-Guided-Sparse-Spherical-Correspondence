"""Shared output helpers for the Color-State Dot Detector video entry points."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import numpy as np

from utils.inference.config import AppConfig
from utils.inference.angular_velocity import AngularVelocityEstimate
from utils.inference.types import FrameSource, ProcessedFrame, json_default
from utils.project import resolve_project_path
from utils.inference.video_visualization import save_angular_velocity_figure

LOGGER = logging.getLogger(__name__)

def _time_statistics(total_ms: float, frame_count: int) -> dict[str, str]:
    return {"all_frames": f"{total_ms:.3f} ms", "per_frame_average": f"{total_ms / max(frame_count, 1):.3f} ms"}

def resolve_camera_path(config: AppConfig, source: FrameSource) -> Path | None:
    image_space = str((source.metadata or {}).get("image_space", ""))
    if image_space == "standardized_ball_roi_bgr":
        config.camera.use_undistortion = False
        return None
    camera_path = source.calibration_path if source.kind == "hikrobot_sequence" and source.calibration_path is not None else resolve_project_path(None, config.paths.camera)
    if source.kind == "hikrobot_sequence" and image_space == "undistorted_bgr":
        config.camera.use_undistortion = False
    return camera_path

def _write_angular_velocity_outputs(output_dir: Path, source: FrameSource, records: list[ProcessedFrame], estimate: AngularVelocityEstimate, config: AppConfig, camera_path: Path | None, timing: dict[str, object]) -> None:
    expected = None if source.metadata is None or source.metadata.get("rotation_rate_rps") is None else float(source.metadata["rotation_rate_rps"])
    speed_rad = None if estimate.angular_velocity_camera_rad_s is None else float(np.linalg.norm(estimate.angular_velocity_camera_rad_s))
    speed_rps = None if speed_rad is None else speed_rad / (2.0 * np.pi)
    summary = {"valid": estimate.valid, "invalid_reason": estimate.invalid_reason, "source_kind": source.kind, "source_label": source.label, "source_metadata": source.metadata_path, "camera_calibration": camera_path, "source_frame_rate_hz": source.frame_rate_hz, "time_source": (source.metadata or {}).get("time_source", "source elapsed_s"), "processed_frame_count": len(records), "valid_pose_count": len(estimate.valid_record_positions), "valid_times_s": estimate.valid_times_s, "angular_velocity_camera_rad_s": estimate.angular_velocity_camera_rad_s, "angular_velocity_template_rad_s": estimate.angular_velocity_template_rad_s, "angular_speed_rad_s": speed_rad, "angular_speed_rps": speed_rps, "capture_label_rps": expected, "rps_error_vs_capture_label": None if speed_rps is None or expected is None else speed_rps - expected, "reference_time_s": estimate.reference_time_s, "reference_rotation_matrix": estimate.reference_rotation_matrix, "timing": timing}
    (output_dir / "angular_velocity.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")
    save_angular_velocity_figure(estimate, output_dir / "angular_velocity.png", expected, config.angular_velocity.plane_residual_threshold, records)

def _write_frame_fit_report(output_dir: Path, records: list[ProcessedFrame], estimate: AngularVelocityEstimate) -> None:
    valid = set(map(int, estimate.valid_record_positions)); inliers = set(map(int, estimate.inlier_record_positions))
    rows = []
    for pos, record in enumerate(records):
        status = "inlier" if pos in inliers else ("valid_pose_not_fitted" if pos in valid else "single_frame_pose_invalid")
        rows.append({"group_position": pos, "png": record.timed.image_name, "timestamp_s": record.timed.timestamp_s, "elapsed_s": record.timed.elapsed_s, "fit_status": status, "reason": None if status == "inlier" else record.result.get("invalid_reason")})
    (output_dir / "frame_fit_report.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")

__all__ = ["_time_statistics", "resolve_camera_path", "_write_angular_velocity_outputs", "_write_frame_fit_report"]

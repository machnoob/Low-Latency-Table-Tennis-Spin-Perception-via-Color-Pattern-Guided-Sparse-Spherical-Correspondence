"""Data structures shared by timestamped video inference utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

@dataclass(frozen=True)
class TimedFrame:
    """One frame with device timestamp_s and elapsed_s relative to burst start."""

    frame_index: int
    timestamp_s: str
    elapsed_s: float
    image_path: Path | None
    image_name: str
    # Geometry in the image coordinate system consumed by the downstream
    # detector.  For standardized complete-ball ROIs this is the circle
    # produced from the YOLO-seg mask during ROI export, after its affine warp
    # into the 60x60 ROI.
    ball_geometry: dict[str, Any] | None = None


@dataclass(frozen=True)
class FrameSource:
    """A time-ordered source with optional capture metadata."""

    kind: str
    label: str
    frame_rate_hz: float
    frames: list[TimedFrame] | None
    metadata_path: Path | None = None
    metadata: dict[str, Any] | None = None
    calibration_path: Path | None = None


@dataclass
class ProcessedFrame:
    """The single-frame pose result retained for sequence-level regression."""

    timed: TimedFrame
    result: dict[str, Any]
    output_dir: Path
    render_image_path: Path | None


@dataclass
class AngularVelocityEstimate:
    """QuateRA plane fit and phase-regression output for a frame sequence."""

    valid: bool
    invalid_reason: str | None
    valid_record_positions: np.ndarray
    inlier_record_positions: np.ndarray
    valid_times_s: np.ndarray
    inlier_times_s: np.ndarray
    plane_residuals: np.ndarray
    wrapped_phase_rad: np.ndarray
    unwrapped_phase_rad: np.ndarray
    fitted_phase_rad: np.ndarray
    phase_residual_rad: np.ndarray
    rotation_plane_singular_values: np.ndarray
    phase_slope_rad_s: float | None
    phase_intercept_rad: float | None
    phase_r_squared: float | None
    angular_velocity_camera_rad_s: np.ndarray | None
    angular_velocity_template_rad_s: np.ndarray | None
    reference_time_s: float | None
    reference_rotation_matrix: np.ndarray | None
    reference_record_position: int | None = None
    reference_trajectory_error_deg: float | None = None
    reference_reprojection_error_deg: float | None = None

    @classmethod
    def unavailable(
        cls,
        reason: str,
        record_positions: np.ndarray,
        times_s: np.ndarray,
    ) -> AngularVelocityEstimate:
        """Create a failed estimate while retaining the available frame indexes."""

        empty = np.empty(0, dtype=np.float64)
        return cls(
            False,
            reason,
            record_positions,
            np.empty(0, dtype=int),
            times_s,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def json_default(value: Any) -> Any:
    """Convert NumPy values while serializing inference diagnostics to JSON."""
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value)!r}")

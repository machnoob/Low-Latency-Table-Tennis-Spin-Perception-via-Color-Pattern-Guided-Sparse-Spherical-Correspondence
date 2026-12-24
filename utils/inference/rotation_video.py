#!/usr/bin/env python3
"""Evaluate fixed-motor ROI groups with the existing center detector and matcher.

Pipeline:
    60x60 ROI -> QueryPatternDotCenterDetector -> coloured dot observations
    -> sphere lifting -> pattern matching / Wahba pose -> group-level QuateRA
    angular-velocity fitting.

No YOLO, ROI cropping, temporal network, or learned pose model is used here.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import shutil
import sys
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.inference.config import AppConfig, load_app_config
from utils.inference.angular_velocity import (
    estimate_angular_velocity,
    validate_angular_velocity_config,
)
from utils.inference.types import ProcessedFrame, TimedFrame, json_default
from utils.inference.matching_benchmark import write_benchmark_tables
from utils.inference.pattern_matching import (
    MATCHING_METHOD_CHOICES,
    PatternMatchingResult,
    matching_method_metadata,
    matching_output_directory,
    resolve_matching_method,
    run_pattern_matcher,
)
from utils.inference.pose_metrics import POSE_METRIC_DEFINITIONS, compute_group_pose_metrics
from utils.io.serialization import TemplateData, load_template
from utils.io.camera_timing import CAMERA_TIME_SOURCE, camera_elapsed_seconds, require_camera_time
from utils.math.geometry import pairwise_geodesic_distance
from utils.math.rotation import rotation_matrix_to_euler_deg
from utils.math.sphere import keypoints_to_unit_sphere
from utils.module.instance_segmentation import (
    QueryPatternDotCenterDetector,
    load_query_pattern_dot_checkpoint,
)
from utils.project import ROOT, resolve_project_path
from utils.reproducibility import set_reproducible_seed
from utils.visualization.projection import project_template_orthographic


LOGGER = logging.getLogger(__name__)
DEFAULT_GROUP_DIR = ROOT / "data/datasets/1ms_speed"
DEFAULT_GROUP_DIR_NAME = "group"
DEFAULT_CHECKPOINT = ROOT / "models/segmentation/checkpoints/best.pt"
DEFAULT_TEMPLATE = ROOT / "data/templates/spindoe_20_color.npz"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/Matching/Motor_Quantitative"
DEFAULT_BALL_CENTER = 29.5
DEFAULT_BALL_RADIUS = 29.5 / 1.2
CAMERA_FRAME_RATE_HZ = 180.0  # Requested acquisition/playback rate, never a motion clock.
COLOR_BGR = ((20, 20, 20), (203, 105, 255), (0, 220, 255), (80, 200, 50))


@dataclass(frozen=True)
class RotationGroup:
    """One contiguous inference window with measured device timestamps."""

    group_id: str
    frame_paths: tuple[Path, ...]
    camera_frame_numbers: tuple[int, ...]
    timestamps_s: tuple[float, ...]
    source_timestamps_s: tuple[float, ...] | None
    source_group_id: str
    source_sequence: str | None
    rotation_rps: float | None


@dataclass(frozen=True)
class CenterPrediction:
    """Valid-state query outputs retained for one ROI."""

    centers: np.ndarray
    color_ids: np.ndarray
    color_probabilities: np.ndarray
    valid_scores: np.ndarray
    query_indices: np.ndarray


def _finite_float(value: Any, field: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _camera_frame_number(value: Any, field: str) -> int:
    """Read one non-negative, integer-valued camera frame counter."""
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer camera frame number")
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{field} must be an integer camera frame number") from error
    try:
        if float(value) != float(number):
            raise ValueError(f"{field} must be an integer camera frame number")
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{field} must be an integer camera frame number") from error
    if number < 0:
        raise ValueError(f"{field} must be non-negative")
    return number


def _load_one_group_manifest(group_dir: Path) -> RotationGroup:
    """Validate one generator manifest and resolve frame paths relative to it."""
    manifest_path = group_dir / "group.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Motor group manifest not found: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    required = {"group_id", "frame_paths", "camera_frame_numbers", "num_frames"}
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ValueError(f"{manifest_path} must contain {sorted(required)}")
    group_id = str(payload["group_id"])
    if group_id != group_dir.name:
        raise ValueError(
            f"group_id={group_id!r} does not match directory {group_dir.name!r}"
        )
    raw_paths = payload["frame_paths"]
    raw_camera_frame_numbers = payload["camera_frame_numbers"]
    if not isinstance(raw_paths, list) or not isinstance(raw_camera_frame_numbers, list):
        raise ValueError(f"frame_paths and camera_frame_numbers must be lists: {manifest_path}")
    if len(raw_paths) != len(raw_camera_frame_numbers) or len(raw_paths) != int(payload["num_frames"]):
        raise ValueError(f"Inconsistent frame count in {manifest_path}")
    if not raw_paths:
        raise ValueError(f"Group must contain at least one frame: {manifest_path}")
    frame_paths: list[Path] = []
    for raw_path in raw_paths:
        relative = Path(str(raw_path))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"frame_paths must stay inside the group directory: {raw_path}")
        frame_path = group_dir / relative
        if not frame_path.is_file():
            raise FileNotFoundError(f"Group frame is missing: {frame_path}")
        frame_paths.append(frame_path)
    camera_frame_numbers = tuple(
        _camera_frame_number(value, f"{manifest_path}:camera_frame_numbers")
        for value in raw_camera_frame_numbers
    )
    if any(later != earlier + 1 for earlier, later in zip(camera_frame_numbers, camera_frame_numbers[1:])):
        raise ValueError(
            f"Camera frame numbers must be consecutive within each group: {manifest_path}"
        )
    require_camera_time(payload, manifest_path)
    raw_source_timestamps = payload.get("timestamps")
    if not isinstance(raw_source_timestamps, list) or len(raw_source_timestamps) != len(frame_paths):
        raise ValueError(f"timestamps must be a list matching frame_paths: {manifest_path}")
    camera_elapsed_seconds(raw_source_timestamps, manifest_path)
    timestamps = tuple(_finite_float(value, f"{manifest_path}:timestamps") for value in raw_source_timestamps)
    source_timestamps = timestamps
    rotation_rps = payload.get("rotation_rps")
    source_sequence = payload.get("source_sequence")
    if source_sequence is not None:
        source_sequence = str(source_sequence)
        component = Path(source_sequence)
        if (
            not source_sequence
            or component.is_absolute()
            or len(component.parts) != 1
            or source_sequence in {".", ".."}
        ):
            raise ValueError(f"Invalid source_sequence in {manifest_path}: {source_sequence!r}")
    return RotationGroup(
        group_id,
        tuple(frame_paths),
        camera_frame_numbers,
        timestamps,
        source_timestamps,
        group_id,
        source_sequence,
        None if rotation_rps is None else _finite_float(rotation_rps, "rotation_rps"),
    )


def load_rotation_groups(group_dir: Path, group_size: int | None) -> list[RotationGroup]:
    """Load motor manifests, preferring materialized ``group/<K>`` windows.

    ``--group-size K`` retains its legacy meaning for older ``group/group_*``
    layouts: split each source group into non-overlapping K-frame windows.  If
    every discovered speed has the newer ``group/K/group_*`` layout, however,
    those pre-materialized windows are loaded directly.  This makes temporal
    window experiments reproducible from exactly the same raw camera runs and
    avoids silently re-splitting another K's groups.
    """
    if not group_dir.is_dir():
        raise FileNotFoundError(f"Motor group directory not found: {group_dir}")

    # Accept all useful entry levels:
    #   <dataset>/<speed>/group/<K>/group_*  (materialized temporal windows)
    #   <dataset>/<speed>/group/group_*      (legacy base groups)
    #   <speed>/group/group_*
    #   <group-root>/group_*                 (single-speed convenience)
    group_roots = sorted(
        speed_dir / DEFAULT_GROUP_DIR_NAME
        for speed_dir in group_dir.iterdir()
        if speed_dir.is_dir() and (speed_dir / DEFAULT_GROUP_DIR_NAME).is_dir()
    )
    if not group_roots and (group_dir / DEFAULT_GROUP_DIR_NAME).is_dir():
        group_roots = [group_dir / DEFAULT_GROUP_DIR_NAME]
    if not group_roots:
        direct_groups = [
            path for path in group_dir.iterdir()
            if path.is_dir() and path.name.startswith("group_")
        ]
        if direct_groups:
            group_roots = [group_dir]
    pre_materialized = False
    if group_size is not None and group_roots:
        if group_size <= 0:
            raise ValueError("--group-size must be positive")
        window_roots = [root / str(group_size) for root in group_roots]
        existing_window_roots = [root for root in window_roots if root.is_dir()]
        if existing_window_roots:
            missing = [root for root in window_roots if not root.is_dir()]
            if missing:
                raise ValueError(
                    f"Materialized {group_size}-frame group directories are incomplete; "
                    f"missing: {', '.join(str(path) for path in missing)}"
                )
            group_roots = window_roots
            pre_materialized = True
    directories = [
        path
        for root in group_roots
        for path in sorted(root.iterdir())
        if path.is_dir() and path.name.startswith("group_")
    ]
    if not directories:
        raise ValueError(
            f"No motor group manifests found in {group_dir}"
        )
    source_groups = [_load_one_group_manifest(directory) for directory in directories]
    if group_size is None or pre_materialized:
        return source_groups
    if group_size <= 0:
        raise ValueError("--group-size must be positive")
    groups: list[RotationGroup] = []
    for source in source_groups:
        full_count = len(source.frame_paths) // group_size
        for sub_index in range(full_count):
            start = sub_index * group_size
            end = start + group_size
            if len(source.frame_paths) == group_size:
                group_id = source.group_id
            else:
                group_id = f"{source.group_id}_n{group_size:03d}_{sub_index:03d}"
            camera_frame_numbers = source.camera_frame_numbers[start:end]
            groups.append(RotationGroup(
                group_id,
                source.frame_paths[start:end],
                camera_frame_numbers,
                source.timestamps_s[start:end],
                None if source.source_timestamps_s is None else source.source_timestamps_s[start:end],
                source.source_group_id,
                source.source_sequence,
                source.rotation_rps,
            ))
    if not groups:
        raise ValueError(
            f"No source group contains a complete {group_size}-frame inference window"
        )
    return groups


def _load_roi(path: Path) -> np.ndarray:
    """Read one exact 60x60 BGR ROI."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Could not read ROI: {path}")
    if image.shape != (60, 60, 3):
        raise ValueError(f"Expected 60x60 BGR ROI, got {image.shape}: {path}")
    return image


def infer_centers(
    model: QueryPatternDotCenterDetector,
    images_bgr: list[np.ndarray],
    device: torch.device,
    score_threshold: float,
    batch_size: int,
) -> list[CenterPrediction]:
    """Run batched center/color/state inference and keep strict valid queries."""
    if not 0.0 <= score_threshold <= 1.0 or batch_size <= 0:
        raise ValueError("score_threshold must lie in [0,1] and batch_size be positive")
    predictions: list[CenterPrediction] = []
    for start in range(0, len(images_bgr), batch_size):
        batch_images = images_bgr[start : start + batch_size]
        rgb = np.stack([
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
            for image in batch_images
        ]).astype(np.float32) / 255.0
        with torch.inference_mode():
            output = model(torch.from_numpy(rgb).to(device))
            color_probabilities = output.color_logits.softmax(-1)
            state_probabilities = output.state_logits.softmax(-1)
            state_ids = state_probabilities.argmax(-1)
            color_ids = color_probabilities.argmax(-1)
        for index in range(len(batch_images)):
            valid_scores = state_probabilities[index, :, 0]
            # The requested rule is strict: predicted semantic state must be
            # valid and P(valid) must be greater than the threshold.
            keep = (state_ids[index] == 0) & (valid_scores > score_threshold)
            query_indices = torch.where(keep)[0]
            predictions.append(CenterPrediction(
                output.centers[index, query_indices].detach().cpu().numpy().astype(np.float32),
                color_ids[index, query_indices].detach().cpu().numpy().astype(np.int64),
                color_probabilities[index, query_indices].detach().cpu().numpy().astype(np.float32),
                valid_scores[query_indices].detach().cpu().numpy().astype(np.float32),
                query_indices.detach().cpu().numpy().astype(np.int64),
            ))
    return predictions


def _dot_observation_rows(
    prediction: CenterPrediction,
    color_names: tuple[str, ...],
) -> list[dict[str, object]]:
    """Create the requested center/color/valid-score debug records."""
    return [
        {
            "observation_index": index,
            "center_x": float(center[0]),
            "center_y": float(center[1]),
            "color": color_names[int(color_id)],
            "color_id": int(color_id),
            "color_probabilities": probabilities,
            "valid_score": float(valid_score),
            "query_index": int(query_index),
        }
        for index, (center, color_id, probabilities, valid_score, query_index) in enumerate(zip(
            prediction.centers,
            prediction.color_ids,
            prediction.color_probabilities,
            prediction.valid_scores,
            prediction.query_indices,
        ))
    ]


def match_single_frame(
    prediction: CenterPrediction,
    template: TemplateData,
    config: AppConfig,
    ball_center_xy: tuple[float, float],
    ball_radius_px: float,
    color_names: tuple[str, ...],
) -> tuple[dict[str, object], PatternMatchingResult | None]:
    """Lift valid dots and solve correspondence through the selected matcher."""
    observations = _dot_observation_rows(prediction, color_names)
    ball_geometry = {
        "roi_ball_center_xy": list(ball_center_xy),
        "roi_ball_radius_px": ball_radius_px,
    }
    minimum = max(3, int(config.pose.min_observations))
    if not len(prediction.centers):
        return {
            "valid": False,
            "invalid_reason": "Center detector produced no valid observations",
            "matching_backend": config.matcher.method,
            "dot_observations": observations,
            "ball_geometry": ball_geometry,
            "matching_time_ms": 0.0,
            "matched_points": 0,
        }, None
    sphere_points, on_ball = keypoints_to_unit_sphere(
        prediction.centers,
        ball_center_xy,
        ball_radius_px,
    )
    for row, is_on_ball in zip(observations, on_ball):
        row["inside_ball"] = bool(is_on_ball)
    if int(on_ball.sum()) < minimum:
        return {
            "valid": False,
            "invalid_reason": (
                f"Only {int(on_ball.sum())} valid observations lie on the ball; need {minimum}"
            ),
            "dot_observations": observations,
            "sphere_points": sphere_points,
            "ball_geometry": ball_geometry,
            "matching_time_ms": 0.0,
            "matched_points": 0,
            "matching_backend": config.matcher.method,
        }, None

    kept_indices = np.flatnonzero(on_ball)
    points = sphere_points[on_ball]
    posteriors = prediction.color_probabilities[on_ball]
    hard_colors = prediction.color_ids[on_ball]
    matcher_posteriors = (
        posteriors
        if config.matcher.method in {"ga", "color_ransac"}
        else None
    )
    matched = run_pattern_matcher(
        config.matcher.method,
        points,
        pairwise_geodesic_distance(points),
        matcher_posteriors,
        prediction.valid_scores[on_ball],
        template,
        config,
        prediction.centers[on_ball],
        ball_center_xy,
        ball_radius_px,
        observation_color_ids=(
            hard_colors if config.matcher.method == "assga" else None
        ),
    )
    hard_correspondences: list[dict[str, object]] = []
    for correspondence in matched.hard_correspondences:
        expanded = dict(correspondence)
        local_index = int(correspondence["observation_index"])
        expanded["observation_index"] = int(kept_indices[local_index])
        hard_correspondences.append(expanded)
    pose = matched.pose
    method_payload = dict(matched.payload)
    # The augmented GA transport is useful as an optional matrix diagnostic,
    # but embedding it in every frame JSON makes benchmark outputs needlessly
    # large.  The common hard correspondences and probabilities are retained.
    method_payload.pop("ga_augmented_transport", None)
    matched_points = sum(
        bool(correspondence.get("match_mass", 0.0))
        for correspondence in hard_correspondences
    )
    result = {
        "valid": bool(pose.valid),
        "invalid_reason": pose.invalid_reason or None,
        "matching_backend": matched.method,
        "rotation_matrix": pose.rotation_matrix,
        "euler_zyx_deg_display_only": rotation_matrix_to_euler_deg(pose.rotation_matrix),
        "weighted_residual": pose.weighted_residual,
        "geodesic_residual_deg": pose.geodesic_residual_deg,
        "effective_match_count": pose.effective_match_count,
        "information_eigenvalues": pose.information_eigenvalues,
        "dot_observations": observations,
        "sphere_points": sphere_points,
        "hard_correspondences": hard_correspondences,
        "ball_geometry": ball_geometry,
        **method_payload,
        "matching_stage_timing_ms": matched.timing_ms,
        "matching_time_ms": matched.matching_time_ms,
        "matched_points": matched_points,
    }
    return result, matched


def _save_frame_visualization(
    path: Path,
    images_bgr: list[np.ndarray],
    records: list[ProcessedFrame],
    estimate: Any,
    template: TemplateData,
) -> None:
    """Save one 4×5 group grid with frame-pose and fitted-motion projections."""
    if len(images_bgr) != len(records):
        raise ValueError("Visualization images and processed records must have equal lengths")
    if len(records) > 20:
        raise ValueError("--visualize supports at most 20 frames per group (a fixed 4×5 grid)")
    if not images_bgr:
        return

    rows, columns, scale, border = 4, 5, 4, 2
    image_height, image_width = images_bgr[0].shape[:2]
    panel_height, panel_width = image_height * scale, image_width * scale
    canvas = np.zeros(
        (rows * panel_height + (rows + 1) * border, columns * panel_width + (columns + 1) * border, 3),
        dtype=np.uint8,
    )
    reference_rotation = (
        Rotation.from_matrix(estimate.reference_rotation_matrix)
        if estimate.valid and estimate.reference_rotation_matrix is not None
        else None
    )
    omega_camera = (
        np.asarray(estimate.angular_velocity_camera_rad_s, dtype=np.float64)
        if reference_rotation is not None and estimate.angular_velocity_camera_rad_s is not None
        else None
    )

    for position, (image_bgr, record) in enumerate(zip(images_bgr, records)):
        if image_bgr.shape[:2] != (image_height, image_width):
            raise ValueError("All group ROI images must share one shape")
        panel = cv2.resize(
            image_bgr,
            (panel_width, panel_height),
            interpolation=cv2.INTER_NEAREST,
        )
        result = record.result
        geometry = result.get("ball_geometry")
        if isinstance(geometry, dict):
            try:
                center_xy = tuple(float(value) for value in geometry["roi_ball_center_xy"])
                radius_px = float(geometry["roi_ball_radius_px"])
            except (KeyError, TypeError, ValueError):
                center_xy, radius_px = (), 0.0
            if len(center_xy) == 2 and radius_px > 0.0:
                # Projections stay in original ROI coordinates until after the
                # sphere projection, so the true circle centre and diameter
                # are respected even when the ball is not canvas-inscribed.
                frame_rotation = np.asarray(result.get("rotation_matrix"), dtype=np.float64)
                if (
                    bool(result.get("valid", False))
                    and frame_rotation.shape == (3, 3)
                    and np.all(np.isfinite(frame_rotation))
                ):
                    points, visible, _ = project_template_orthographic(
                        template.points,
                        frame_rotation,
                        center_xy,
                        radius_px,
                    )
                    for point in points[visible]:
                        rendered = tuple(int(round(value * scale)) for value in point)
                        cv2.drawMarker(
                            panel,
                            rendered,
                            (0, 0, 255),
                            cv2.MARKER_SQUARE,
                            7,
                            1,
                            cv2.LINE_AA,
                        )
                if (
                    reference_rotation is not None
                    and omega_camera is not None
                    and estimate.reference_time_s is not None
                ):
                    delta_time = record.timed.elapsed_s - float(estimate.reference_time_s)
                    fitted_rotation = (
                        Rotation.from_rotvec(omega_camera * delta_time) * reference_rotation
                    ).as_matrix()
                    points, visible, _ = project_template_orthographic(
                        template.points,
                        fitted_rotation,
                        center_xy,
                        radius_px,
                    )
                    for point in points[visible]:
                        rendered = tuple(int(round(value * scale)) for value in point)
                        cv2.drawMarker(
                            panel,
                            rendered,
                            (255, 255, 255),
                            cv2.MARKER_STAR,
                            9,
                            1,
                            cv2.LINE_AA,
                        )
                for observation in result.get("dot_observations", []):
                    color_id = int(observation["color_id"])
                    if not 0 <= color_id < len(COLOR_BGR):
                        continue
                    point = (
                        int(round(float(observation["center_x"]) * scale)),
                        int(round(float(observation["center_y"]) * scale)),
                    )
                    cv2.drawMarker(
                        panel,
                        point,
                        COLOR_BGR[color_id],
                        cv2.MARKER_CROSS,
                        9,
                        1,
                        cv2.LINE_AA,
                    )
        row, column = divmod(position, columns)
        top = border + row * (panel_height + border)
        left = border + column * (panel_width + border)
        canvas[top : top + panel_height, left : left + panel_width] = panel
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise IOError(f"Could not write visualization: {path}")


def adjacent_angular_velocity_statistics(
    results: list[dict[str, object]],
    timestamps_s: tuple[float, ...],
) -> dict[str, object]:
    """Compute ΔR/dt only for adjacent frames with two valid poses."""
    vectors: list[np.ndarray] = []
    speeds_rps: list[float] = []
    pair_indices: list[list[int]] = []
    for index in range(len(results) - 1):
        if not bool(results[index].get("valid", False)) or not bool(results[index + 1].get("valid", False)):
            continue
        dt = timestamps_s[index + 1] - timestamps_s[index]
        if dt <= 0.0:
            continue
        first = np.asarray(results[index]["rotation_matrix"], dtype=np.float64)
        second = np.asarray(results[index + 1]["rotation_matrix"], dtype=np.float64)
        relative = second @ first.T
        vector = Rotation.from_matrix(relative).as_rotvec() / dt
        vectors.append(vector)
        speeds_rps.append(float(np.linalg.norm(vector) / (2.0 * np.pi)))
        pair_indices.append([index, index + 1])
    if not vectors:
        return {
            "adjacent_valid_pair_count": 0,
            "adjacent_frame_pairs": [],
            "angular_velocity_vectors_rad_s": [],
            "angular_speed_rps": [],
            "mean_angular_velocity_rad_s": None,
            "std_angular_velocity_rad_s": None,
            "mean_speed_rps": None,
            "std_speed_rps": None,
        }
    vector_array = np.stack(vectors)
    speed_array = np.asarray(speeds_rps, dtype=np.float64)
    return {
        "adjacent_valid_pair_count": len(vectors),
        "adjacent_frame_pairs": pair_indices,
        "angular_velocity_vectors_rad_s": vector_array,
        "angular_speed_rps": speed_array,
        "mean_angular_velocity_rad_s": vector_array.mean(axis=0),
        "std_angular_velocity_rad_s": vector_array.std(axis=0),
        "mean_speed_rps": float(speed_array.mean()),
        "std_speed_rps": float(speed_array.std()),
    }


def process_group(
    group: RotationGroup,
    model: QueryPatternDotCenterDetector,
    template: TemplateData,
    config: AppConfig,
    device: torch.device,
    output_dir: Path,
    score_threshold: float,
    batch_size: int,
    ball_center_xy: tuple[float, float],
    ball_radius_px: float,
    visualize: bool,
) -> dict[str, object]:
    """Run one group through detection, matching, and robust velocity fitting."""
    sequence_name = group.source_sequence or "unknown_sequence"
    group_output = output_dir / sequence_name / group.group_id
    group_output.mkdir(parents=True)
    start = perf_counter()
    images = [_load_roi(path) for path in group.frame_paths]
    predictions = infer_centers(
        model, images, device, score_threshold, batch_size,
    )
    frame_results: list[dict[str, object]] = []
    records: list[ProcessedFrame] = []
    first_timestamp = group.timestamps_s[0]
    for frame_index, (image, image_path, camera_frame_number, timestamp, prediction) in enumerate(zip(
        images,
        group.frame_paths,
        group.camera_frame_numbers,
        group.timestamps_s,
        predictions,
    )):
        result, _ = match_single_frame(
            prediction,
            template,
            config,
            ball_center_xy,
            ball_radius_px,
            tuple(model.COLOR_NAMES),
        )
        elapsed_s = timestamp - first_timestamp
        result.update({
            "frame_index": frame_index,
            "camera_frame_number": camera_frame_number,
            "timestamp": timestamp,
            "camera_time_s": timestamp,
            "elapsed_s": elapsed_s,
            "time_source": CAMERA_TIME_SOURCE,
            "image": image_path.name,
        })
        if group.source_timestamps_s is not None:
            result["source_timestamp"] = group.source_timestamps_s[frame_index]
        frame_path = group_output / f"frame_{frame_index:03d}.json"
        frame_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=json_default) + "\n",
            encoding="utf-8",
        )
        timed = TimedFrame(
            frame_index,
            f"{timestamp:.9f}",
            elapsed_s,
            image_path,
            image_path.name,
        )
        frame_results.append(result)
        records.append(ProcessedFrame(timed, result, group_output, image_path))

    estimate = estimate_angular_velocity(
        records,
        config.angular_velocity,
        config.seed,
    )
    pose_metrics = compute_group_pose_metrics(records, estimate)
    if visualize:
        _save_frame_visualization(
            group_output / "group_visualization.png",
            images,
            records,
            estimate,
            template,
        )
    adjacent = adjacent_angular_velocity_statistics(frame_results, group.timestamps_s)
    valid_pose_count = sum(bool(result.get("valid", False)) for result in frame_results)
    matching_times_ms = [float(result["matching_time_ms"]) for result in frame_results]
    matched_counts = [int(result["matched_points"]) for result in frame_results]
    assga_statistics = [
        result["assga"]
        for result in frame_results
        if isinstance(result.get("assga"), dict)
    ]
    estimated_velocity_rps = (
        None
        if estimate.angular_velocity_camera_rad_s is None
        else float(np.linalg.norm(estimate.angular_velocity_camera_rad_s) / (2.0 * np.pi))
    )
    duration_ms = (group.timestamps_s[-1] - group.timestamps_s[0]) * 1000.0
    summary = {
        "matching_backend": config.matcher.method,
        "group_id": group.group_id,
        "source_group_id": group.source_group_id,
        "source_sequence": group.source_sequence,
        "expected_velocity_rps": group.rotation_rps,
        "num_frames": len(frame_results),
        "duration_ms": duration_ms,
        "time_source": CAMERA_TIME_SOURCE,
        "camera_frame_rate_hz": (
            (len(group.timestamps_s) - 1) / (group.timestamps_s[-1] - group.timestamps_s[0])
            if len(group.timestamps_s) > 1 else None
        ),
        "camera_frame_start": group.camera_frame_numbers[0],
        "camera_frame_end": group.camera_frame_numbers[-1],
        "valid": estimate.valid,
        "invalid_reason": estimate.invalid_reason,
        "mean_matched_points": float(np.mean(matched_counts)),
        "matching_time_ms": float(np.mean(matching_times_ms)),
        "total_matching_time_ms": float(np.sum(matching_times_ms)),
        "valid_pose_count": valid_pose_count,
        "ransac_inlier_count": len(estimate.inlier_record_positions),
        "angular_velocity_camera_rad_s": estimate.angular_velocity_camera_rad_s,
        "angular_velocity_template_rad_s": estimate.angular_velocity_template_rad_s,
        "angular_velocity": estimated_velocity_rps,
        "angular_velocity_std": adjacent["std_speed_rps"],
        "estimated_velocity_rps": estimated_velocity_rps,
        "phase_r_squared": estimate.phase_r_squared,
        **pose_metrics,
        "adjacent_rotation_statistics": adjacent,
        "processing_time_s": perf_counter() - start,
    }
    if assga_statistics:
        triggered = [
            statistics for statistics in assga_statistics
            if bool(statistics["ambiguous"])
        ]
        easy = [
            statistics for statistics in assga_statistics
            if not bool(statistics["ambiguous"])
        ]
        summary.update({
            "mean_original_candidate_count": float(np.mean([
                float(statistics["original_candidate_count"])
                for statistics in assga_statistics
            ])),
            "mean_retained_candidate_count": float(np.mean([
                float(statistics["retained_candidate_count"])
                for statistics in assga_statistics
            ])),
            "mean_graph_edge_count": float(np.mean([
                float(statistics["graph_edge_count"])
                for statistics in assga_statistics
            ])),
            "mean_pruning_ratio": float(np.mean([
                float(statistics["pruning_ratio"])
                for statistics in assga_statistics
            ])),
            "mean_hungarian_rows": float(np.mean([
                float(statistics["hungarian_matrix_shape"][0])
                for statistics in assga_statistics
            ])),
            "mean_hungarian_columns": float(np.mean([
                float(statistics["hungarian_matrix_shape"][1])
                for statistics in assga_statistics
            ])),
            "ambiguous_frame_ratio": len(triggered) / len(frame_results),
            "refinement_triggered_frame_count": len(triggered),
            "easy_frame_count": len(easy),
            "mean_assignment_hypotheses_evaluated": (
                float(np.mean([
                    float(statistics["assignment_hypotheses_evaluated"])
                    for statistics in triggered
                ])) if triggered else 0.0
            ),
            "mean_assignment_hypotheses_per_frame": float(np.mean([
                float(statistics["assignment_hypotheses_evaluated"])
                for statistics in assga_statistics
            ])),
            "mean_hypotheses_evaluated_per_triggered_frame": (
                float(np.mean([
                    float(statistics["assignment_hypotheses_evaluated"])
                    for statistics in triggered
                ])) if triggered else 0.0
            ),
            "mean_easy_frame_runtime_ms": (
                float(np.mean([float(statistics["easy_frame_runtime_ms"]) for statistics in easy]))
                if easy else None
            ),
            "mean_ambiguous_frame_runtime_ms": (
                float(np.mean([
                    float(statistics["ambiguous_frame_runtime_ms"])
                    for statistics in triggered
                ])) if triggered else None
            ),
            "mean_refinement_frame_runtime_ms": (
                float(np.mean([
                    float(statistics["ambiguous_frame_runtime_ms"])
                    for statistics in triggered
                ])) if triggered else None
            ),
        })
    (group_output / "angular_velocity.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )
    return summary


def write_summary_csv(path: Path, summaries: list[dict[str, object]]) -> None:
    """Write the requested scalar comparison table."""
    fieldnames = (
        "source_sequence",
        "expected_velocity",
        "group_id",
        "num_frames",
        "duration_ms",
        "estimated_velocity",
        "std_velocity",
        "mean_reprojection_geodesic_error_deg",
        "mean_pose_trajectory_error_deg",
        "mean_pose_continuity_error_deg",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            writer.writerow({
                "source_sequence": summary["source_sequence"],
                "expected_velocity": summary["expected_velocity_rps"],
                "group_id": summary["group_id"],
                "num_frames": summary["num_frames"],
                "duration_ms": summary["duration_ms"],
                "estimated_velocity": summary["estimated_velocity_rps"],
                "std_velocity": summary["angular_velocity_std"],
                "mean_reprojection_geodesic_error_deg": summary["mean_reprojection_geodesic_error_deg"],
                "mean_pose_trajectory_error_deg": summary["mean_pose_trajectory_error_deg"],
                "mean_pose_continuity_error_deg": summary["mean_pose_continuity_error_deg"],
            })


def build_parser() -> argparse.ArgumentParser:
    """Build the fixed-rotation experiment CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-dir", type=Path, default=DEFAULT_GROUP_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Experiment output root; a method-specific subdirectory is appended",
    )
    parser.add_argument("--config", type=Path, help="Optional matching/pose YAML overlay")
    parser.add_argument(
        "--matcher",
        "--matching-method",
        dest="matching_method",
        choices=MATCHING_METHOD_CHOICES,
        help="Override matcher.method from config",
    )
    parser.add_argument("--ransac-iters", type=int, help="RANSAC maximum hypotheses")
    parser.add_argument(
        "--ransac-threshold", type=float,
        help="RANSAC spherical inlier threshold in degrees",
    )
    parser.add_argument("--ransac-min-inliers", type=int)
    parser.add_argument("--ransac-confidence", type=float)
    parser.add_argument(
        "--ambiguity-margin", type=float,
        help="Adaptive Sparse GA mean assignment-margin trigger threshold",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--score-threshold", "--valid-threshold", dest="score_threshold", type=float,
        help="Shared Color-State Dot Detector valid-score threshold",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        help="Optionally split source group manifests into full N-frame subwindows",
    )
    parser.add_argument(
        "--max-groups",
        type=int,
        help="Optional debugging limit applied after group-size subdivision",
    )
    parser.add_argument("--ball-center-x", type=float, default=DEFAULT_BALL_CENTER)
    parser.add_argument("--ball-center-y", type=float, default=DEFAULT_BALL_CENTER)
    parser.add_argument("--radius", type=float, default=DEFAULT_BALL_RADIUS)
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Save one 4×5 group grid: coloured centres, frame-pose squares, and fitted-motion stars",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    """Execute every selected motor group independently."""
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    group_dir = resolve_project_path(args.group_dir, DEFAULT_GROUP_DIR)
    checkpoint = resolve_project_path(args.checkpoint, DEFAULT_CHECKPOINT)
    template_path = resolve_project_path(args.template, DEFAULT_TEMPLATE)
    output_root = resolve_project_path(args.output_dir, DEFAULT_OUTPUT_DIR)
    if not checkpoint.is_file() or not template_path.is_file():
        raise FileNotFoundError("Center-detector checkpoint or SpinDOE template is missing")
    if args.batch_size <= 0 or args.radius <= 0.0:
        raise ValueError("--batch-size and --radius must be positive")
    if not all(math.isfinite(value) for value in (args.ball_center_x, args.ball_center_y, args.radius)):
        raise ValueError("Fixed ball center and radius must be finite")

    config = load_app_config(args.config)
    config.matcher.method = resolve_matching_method(
        args.matching_method,
        config.matcher.method,
    )
    for argument, field in (
        (args.ransac_iters, "iterations"),
        (args.ransac_threshold, "threshold_deg"),
        (args.ransac_min_inliers, "min_inliers"),
        (args.ransac_confidence, "confidence"),
    ):
        if argument is not None:
            setattr(config.wahba_ransac, field, argument)
    if args.ambiguity_margin is not None:
        config.assga.ambiguity_margin = args.ambiguity_margin
    config.matcher.validate()
    if config.matcher.method == "assga":
        config.assga.validate()
    elif config.matcher.method == "spindoe":
        config.spindoe_hashing.validate()
    elif config.matcher.method in {"wahba_ransac", "color_ransac"}:
        config.wahba_ransac.validate()
    elif config.matcher.method == "ga":
        config.ga.validate()
    output_dir = matching_output_directory(output_root, config.matcher.method, config)
    set_reproducible_seed(config.seed)
    validate_angular_velocity_config(config.angular_velocity)
    groups = load_rotation_groups(group_dir, args.group_size)
    if args.max_groups is not None:
        if args.max_groups <= 0:
            raise ValueError("--max-groups must be positive")
        groups = groups[: args.max_groups]
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA was requested but is unavailable: {device}")
    model = load_query_pattern_dot_checkpoint(checkpoint, device)
    threshold = (
        float(model.hparams.score_threshold)
        if args.score_threshold is None
        else float(args.score_threshold)
    )
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("--score-threshold must lie in [0,1]")
    template = load_template(
        template_path,
        config.template.num_points,
        config.template.num_colors,
    )
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists: {output_dir}; pass --overwrite to replace it")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    LOGGER.info(
        "Selected matcher=%s; outputs will be written to %s",
        config.matcher.method,
        output_dir,
    )

    summaries: list[dict[str, object]] = []
    for index, group in enumerate(groups, start=1):
        LOGGER.info(
            "Processing group %d/%d: %s/%s (%d frames)",
            index,
            len(groups),
            group.source_sequence,
            group.group_id,
            len(group.frame_paths),
        )
        summaries.append(process_group(
            group,
            model,
            template,
            config,
            device,
            output_dir,
            threshold,
            args.batch_size,
            (args.ball_center_x, args.ball_center_y),
            args.radius,
            args.visualize,
        ))

    summaries_by_sequence: dict[str, list[dict[str, object]]] = {}
    for summary in summaries:
        sequence_name = str(summary.get("source_sequence") or "unknown_sequence")
        summaries_by_sequence.setdefault(sequence_name, []).append(summary)
    summary_csvs: dict[str, str] = {}
    for sequence_name, sequence_summaries in summaries_by_sequence.items():
        sequence_output = output_dir / sequence_name
        summary_csv = sequence_output / "angular_velocity_summary.csv"
        write_summary_csv(summary_csv, sequence_summaries)
        sequence_summary = {
            "format": "motor_rotation_inference_sequence_v2",
            "matching_backend": config.matcher.method,
            "source_sequence": sequence_name,
            "group_count": len(sequence_summaries),
            "valid_group_count": sum(bool(item["valid"]) for item in sequence_summaries),
            "groups": sequence_summaries,
        }
        (sequence_output / "inference_summary.json").write_text(
            json.dumps(sequence_summary, ensure_ascii=False, indent=2, default=json_default) + "\n",
            encoding="utf-8",
        )
        summary_csvs[sequence_name] = str(summary_csv)

    run_summary = {
        "format": "motor_rotation_inference_v2",
        "matcher": matching_method_metadata(config.matcher.method, config),
        "group_dir": str(group_dir.resolve()),
        "output_root": str(output_root.resolve()),
        "output_directory": str(output_dir.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "template": str(template_path.resolve()),
        "score_threshold": threshold,
        "pose_metric_definitions": POSE_METRIC_DEFINITIONS,
        "ball_center_xy": [args.ball_center_x, args.ball_center_y],
        "ball_radius_px": args.radius,
        "group_size_override": args.group_size,
        "group_count": len(summaries),
        "valid_group_count": sum(bool(summary["valid"]) for summary in summaries),
        "summary_csvs": summary_csvs,
        "groups": summaries,
    }
    (output_dir / "inference_summary.json").write_text(
        json.dumps(run_summary, ensure_ascii=False, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )
    benchmark_rows: list[dict[str, object]] = []
    for summary in summaries:
        estimated = summary["estimated_velocity_rps"]
        gt = summary["expected_velocity_rps"]
        absolute_error = (
            None if estimated is None or gt is None
            else abs(float(estimated) - float(gt))
        )
        benchmark_rows.append({
            "time_source": CAMERA_TIME_SOURCE,
            "speed_level": summary["source_sequence"] or "unknown_sequence",
            "group_id": summary["group_id"],
            "num_frames": summary["num_frames"],
            "duration_ms": summary["duration_ms"],
            "estimated_angular_velocity": estimated,
            "mean_matched_points": summary["mean_matched_points"],
            "matching_time_ms": summary["matching_time_ms"],
            "total_matching_time_ms": summary["total_matching_time_ms"],
            "gt_angular_velocity": gt,
            "absolute_error": absolute_error,
            "relative_error": (
                None if absolute_error is None or float(gt) == 0.0
                else absolute_error / abs(float(gt))
            ),
            "reprojection_geodesic_error_count": summary["reprojection_geodesic_error_count"],
            "mean_reprojection_geodesic_error_deg": summary["mean_reprojection_geodesic_error_deg"],
            "std_reprojection_geodesic_error_deg": summary["std_reprojection_geodesic_error_deg"],
            "max_reprojection_geodesic_error_deg": summary["max_reprojection_geodesic_error_deg"],
            "pose_trajectory_error_count": summary["pose_trajectory_error_count"],
            "mean_pose_trajectory_error_deg": summary["mean_pose_trajectory_error_deg"],
            "std_pose_trajectory_error_deg": summary["std_pose_trajectory_error_deg"],
            "max_pose_trajectory_error_deg": summary["max_pose_trajectory_error_deg"],
            "pose_continuity_error_count": summary["pose_continuity_error_count"],
            "mean_pose_continuity_error_deg": summary["mean_pose_continuity_error_deg"],
            "std_pose_continuity_error_deg": summary["std_pose_continuity_error_deg"],
            "max_pose_continuity_error_deg": summary["max_pose_continuity_error_deg"],
            "angular_velocity_valid": summary["valid"],
            "angular_velocity_failure_reason": summary["invalid_reason"],
            "mean_original_candidate_count": summary.get("mean_original_candidate_count"),
            "mean_retained_candidate_count": summary.get("mean_retained_candidate_count"),
            "mean_graph_edge_count": summary.get("mean_graph_edge_count"),
            "mean_pruning_ratio": summary.get("mean_pruning_ratio"),
            "mean_hungarian_rows": summary.get("mean_hungarian_rows"),
            "mean_hungarian_columns": summary.get("mean_hungarian_columns"),
            "ambiguous_frame_ratio": summary.get("ambiguous_frame_ratio"),
            "refinement_triggered_frame_count": summary.get("refinement_triggered_frame_count"),
            "easy_frame_count": summary.get("easy_frame_count"),
            "mean_hypotheses_evaluated_per_triggered_frame": summary.get(
                "mean_hypotheses_evaluated_per_triggered_frame"
            ),
            "mean_easy_frame_runtime_ms": summary.get("mean_easy_frame_runtime_ms"),
            "mean_refinement_frame_runtime_ms": summary.get("mean_refinement_frame_runtime_ms"),
            "mean_assignment_hypotheses_evaluated": summary.get(
                "mean_assignment_hypotheses_evaluated"
            ),
            "mean_assignment_hypotheses_per_frame": summary.get(
                "mean_assignment_hypotheses_per_frame"
            ),
            "mean_ambiguous_frame_runtime_ms": summary.get(
                "mean_ambiguous_frame_runtime_ms"
            ),
        })
    speed_rows = write_benchmark_tables(output_dir, benchmark_rows)
    method_metadata = matching_method_metadata(config.matcher.method, config)
    benchmark_config = {
        "method": method_metadata,
        "group_dir": str(group_dir),
        "checkpoint": str(checkpoint),
        "template": str(template_path),
        "output_root": str(output_root),
        "output_dir": str(output_dir),
        "device": str(device),
        "batch_size": args.batch_size,
        "group_size": args.group_size,
        "valid_threshold": threshold,
        "ball_center_xy": [args.ball_center_x, args.ball_center_y],
        "ball_radius_px": args.radius,
        "requested_frame_rate_hz": CAMERA_FRAME_RATE_HZ,
        "time_source": CAMERA_TIME_SOURCE,
        "matching_time_definition": (
            "mean per frame over all frames; selected correspondence method only. "
            "It excludes ROI loading, detector inference, sphere lifting, external "
            "Wahba validation, angular-velocity fitting, visualization, and file I/O. "
            "RANSAC and Color-RANSAC timing include tentative construction, hypothesis "
            "generation/evaluation, and final all-inlier Wahba refinement. "
            "ASSGA timing includes candidate pruning, sparse "
            "compatibility construction, one propagation and Hungarian solve; "
            "only ambiguous frames additionally include bounded low-margin "
            "assignment alternatives and pose-conditioned verification/refinement."
        ),
        "pose_metric_definitions": POSE_METRIC_DEFINITIONS,
        "app_config": config.to_dict(),
        "group_count": len(benchmark_rows),
    }
    (output_dir / "config.json").write_text(
        json.dumps(benchmark_config, ensure_ascii=False, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "matching_method": config.matcher.method,
        "output_root": str(output_root),
        "output_dir": str(output_dir),
        "group_count": len(summaries),
        "valid_group_count": run_summary["valid_group_count"],
        "speed_summary": speed_rows,
        "summary_csvs": summary_csvs,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Color-State Dot Detector, selectable pattern matching, and group execution."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch

from utils.inference.config import AppConfig
from utils.inference.pattern_matching import run_pattern_matcher
from utils.io.serialization import TemplateData, load_template
from utils.math.geometry import pairwise_geodesic_distance
from utils.math.rotation import rotation_matrix_to_euler_deg
from utils.math.sphere import keypoints_to_unit_sphere
from utils.module.instance_segmentation import QueryPatternDotCenterDetector
from utils.visualization import save_matching_figure, save_matrix_figure
from .angular_velocity import estimate_angular_velocity
from .video_output import (
    _time_statistics,
    _write_angular_velocity_outputs,
    _write_frame_fit_report,
)
from .roi_sequence import _load_sequence_image
from .types import FrameSource, ProcessedFrame, json_default
from .video_visualization import save_group_pose_debug_grid, save_pose_comparison_video


LOGGER = logging.getLogger(__name__)


def summarize_motion_blur_risk(summaries: list[dict[str, object]]) -> dict[str, object]:
    """Summarize completed group results without assigning causes to failures."""
    succeeded = [summary for summary in summaries if bool(summary["valid"])]
    failed = [summary for summary in summaries if not bool(summary["valid"])]
    speeds = np.asarray([float(summary["angular_speed_rps"]) for summary in succeeded], dtype=np.float64)
    success_instances = np.asarray([
        float(summary["instance_detection"]["mean_instances_per_frame"])  # type: ignore[index]
        for summary in succeeded
    ], dtype=np.float64)
    reference_instances = float(np.median(success_instances)) if len(success_instances) else None
    failure_rows: list[dict[str, object]] = []
    for summary in failed:
        detection = summary["instance_detection"]  # type: ignore[assignment]
        mean_instances = float(detection["mean_instances_per_frame"])  # type: ignore[index]
        failure_rows.append({
            "group": summary["group"],
            "frame_count": summary["frame_count"],
            "failure_reason": summary["invalid_reason"],
            "instance_detection": detection,
            "possible_instance_detection_degradation": (
                reference_instances is not None and mean_instances < 0.6 * reference_instances
            ),
        })
    return {
        "successful_group_count": len(succeeded),
        "successful_angular_speed_rps": {
            "min": float(speeds.min()) if len(speeds) else None,
            "max": float(speeds.max()) if len(speeds) else None,
            "median": float(np.median(speeds)) if len(speeds) else None,
            "p95": float(np.percentile(speeds, 95.0)) if len(speeds) else None,
        },
        "successful_mean_instances_per_frame_median": reference_instances,
        "failed_groups": failure_rows,
        "interpretation": (
            "A failed group has no reliable angular-speed estimate, so high speed cannot be assigned as its cause. "
            "possible_instance_detection_degradation flags failures whose mean detected instances are below 60% "
            "of the successful-group median; inspect their pose_debug_group.png before attributing failure to motion blur."
        ),
    }


def validate_center_video_config(config: AppConfig) -> None:
    """Validate settings used by the Color-State Dot Detector video path."""
    detector = config.center_detector
    if config.ball_roi.standardized_roi_size != 60:
        raise ValueError("Color-State Dot Detector expects ball_roi.standardized_roi_size=60")
    if not 0.0 <= detector.score_threshold <= 1.0:
        raise ValueError("center_detector.score_threshold must be in [0,1]")
    if detector.num_colors < 2 or detector.max_instances <= 0 or detector.batch_size <= 0:
        raise ValueError("center detector colors/max_instances/batch_size must be positive")
    if config.pose.min_observations < 3 or config.pose.min_observations > detector.max_instances:
        raise ValueError("pose.min_observations must lie in [3, center_detector.max_instances]")
    config.matcher.validate()
    if config.matcher.method == "assga":
        config.assga.validate()
    elif config.matcher.method == "spindoe":
        config.spindoe_hashing.validate()
    elif config.matcher.method in {"wahba_ransac", "color_ransac"}:
        config.wahba_ransac.validate()
    elif config.matcher.method == "ga":
        config.ga.validate()


def load_center_template(template_path: Path, config: AppConfig) -> TemplateData:
    """Load the colored template used by center observations and the matcher."""
    template = load_template(template_path, config.template.num_points, config.center_detector.num_colors)
    if int(template.color_ids.max(initial=-1)) >= config.center_detector.num_colors:
        raise ValueError("Template contains a color outside center_detector.num_colors")
    return template


def _resolve_roi_ball_geometry(
    exported_geometry: dict[str, object] | None,
    config: AppConfig,
) -> dict[str, object]:
    """Validate the per-frame YOLO-seg circle used to create a standardized ROI."""
    if exported_geometry is None:
        raise ValueError(
            "Missing per-frame YOLO-seg ROI geometry. Rebuild the real-rally groups with "
            "experiment/dataset/group_complete_rois.py, or re-export complete ROIs if their JSON sidecars are absent."
        )
    try:
        center = np.asarray(exported_geometry["roi_ball_center_xy"], dtype=np.float64)
        radius = float(exported_geometry["roi_ball_radius_px"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid exported ROI ball geometry") from error
    size = config.ball_roi.standardized_roi_size
    if center.shape != (2,) or not np.isfinite(center).all() or not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("Exported ROI ball geometry must contain a finite center and positive radius")
    if np.any(center < 0.0) or np.any(center >= size):
        raise ValueError(f"Exported ROI ball center {center.tolist()} lies outside {size}x{size} ROI")
    confidence = exported_geometry.get("yolo_confidence")
    return {
        # These legacy output names are consumed by the existing visualization
        # functions.  Their coordinate space is explicitly standardized ROI,
        # not the original camera image.
        "center_xy_full": (float(center[0]), float(center[1])),
        "radius_px_full": radius,
        "bbox_xyxy": (0, 0, size, size),
        "confidence": None if confidence is None else float(confidence),
        "coordinate_space": "standardized_ball_roi",
        "geometry_source": str(exported_geometry.get("geometry_source", "yolo_seg_mask_circle_fit")),
        "source_yolo_seg_center_xy_full": exported_geometry.get("source_yolo_seg_center_xy_full"),
        "source_yolo_seg_radius_px_full": exported_geometry.get("source_yolo_seg_radius_px_full"),
        "mask_circle_fit_rms_px": exported_geometry.get("mask_circle_fit_rms_px"),
        "mask_circle_area_ratio": exported_geometry.get("mask_circle_area_ratio"),
        "metadata_path": exported_geometry.get("metadata_path"),
    }


def _infer_center_frame(
    image_bgr: np.ndarray,
    image_name: str,
    output_dir: Path,
    centers: np.ndarray,
    color_ids: np.ndarray,
    color_probabilities: np.ndarray,
    valid_scores: np.ndarray,
    query_indices: np.ndarray,
    template: TemplateData,
    config: AppConfig,
    write_diagnostics: bool,
    exported_geometry: dict[str, object] | None,
) -> dict[str, object]:
    """Lift retained centers and solve correspondence through the shared matcher."""
    ball_geometry = _resolve_roi_ball_geometry(exported_geometry, config)
    circle_center = tuple(ball_geometry["center_xy_full"])
    circle_radius = float(ball_geometry["radius_px_full"])
    rows = [
        {
            "observation_index": index,
            "u": float(center[0]),
            "v": float(center[1]),
            "detection_confidence": float(score),
            "valid_score": float(score),
            "color_id": int(color_id),
            "query_index": int(query_index),
            **{f"p_color_{color}": float(value) for color, value in enumerate(probabilities)},
        }
        for index, (center, color_id, probabilities, score, query_index) in enumerate(
            zip(centers, color_ids, color_probabilities, valid_scores, query_indices)
        )
    ]
    base: dict[str, object] = {
        "image": image_name,
        "detector_keypoints": rows,
        "color_posteriors": color_probabilities,
        "ball_geometry": ball_geometry,
        "observation_backend": "query_pattern_dot_center_detector",
        "matching_backend": config.matcher.method,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    minimum = max(3, config.pose.min_observations)
    if not len(centers):
        return {**base, "valid": False, "invalid_reason": "Center detector produced no valid observations"}
    sphere_points, on_ball = keypoints_to_unit_sphere(centers, circle_center, circle_radius)
    base["sphere_points"] = sphere_points
    if int(on_ball.sum()) < minimum:
        return {
            **base,
            "valid": False,
            "invalid_reason": f"Only {int(on_ball.sum())} valid centers lie on the ball; need {minimum}",
        }
    kept = np.flatnonzero(on_ball)
    points = sphere_points[on_ball]
    posteriors = color_probabilities[on_ball]
    hard_colors = color_ids[on_ball]
    confidences = valid_scores[on_ball]
    distance_start = perf_counter()
    observation_distances = pairwise_geodesic_distance(points)
    observation_distance_ms = (perf_counter() - distance_start) * 1000.0
    matched = run_pattern_matcher(
        config.matcher.method,
        points,
        observation_distances,
        posteriors if config.matcher.method in {"ga", "color_ransac"} else None,
        confidences,
        template,
        config,
        centers[on_ball],
        circle_center,
        circle_radius,
        observation_color_ids=(
            hard_colors if config.matcher.method == "assga" else None
        ),
    )
    hard: list[dict[str, object]] = []
    for correspondence in matched.hard_correspondences:
        expanded = dict(correspondence)
        local_index = int(correspondence["observation_index"])
        expanded["original_observation_index"] = int(kept[local_index])
        hard.append(expanded)
    method_payload = dict(matched.payload)
    augmented_transport = method_payload.pop("ga_augmented_transport", None)
    if write_diagnostics:
        matrix_stem = matched.diagnostic_matrix_name
        np.save(output_dir / f"{matrix_stem}.npy", matched.diagnostic_matrix)
        if augmented_transport is not None:
            np.save(output_dir / "ga_augmented_transport.npy", augmented_transport)
        save_matrix_figure(
            matched.diagnostic_matrix,
            output_dir / f"{matrix_stem}.png",
            matrix_stem.replace("_", " "),
            [str(value) for value in template.point_ids],
            [str(value) for value in kept],
        )
        save_matching_figure(
            points, template.points, hard,
            template.color_names, output_dir / "matching_visualization.png",
        )
    pose = matched.pose
    return {
        **base,
        "valid": bool(pose.valid),
        "invalid_reason": pose.invalid_reason,
        "rotation_matrix": pose.rotation_matrix,
        "euler_zyx_deg_display_only": rotation_matrix_to_euler_deg(pose.rotation_matrix),
        "weighted_residual": pose.weighted_residual,
        "geodesic_residual_deg": pose.geodesic_residual_deg,
        "effective_match_count": pose.effective_match_count,
        "information_eigenvalues": pose.information_eigenvalues,
        "hard_correspondences": hard,
        "dustbin_observations": [
            int(kept[int(correspondence["observation_index"])])
            for correspondence in matched.hard_correspondences
            if bool(correspondence.get("dustbin", False))
        ],
        **method_payload,
        "matching_stage_timing_ms": {
            "pairwise_geometry_ms": observation_distance_ms,
            **matched.timing_ms,
        },
        "config": config.to_dict(),
    }


def infer_center_roi_batch(
    images_bgr: list[np.ndarray],
    image_names: list[str],
    output_dirs: list[Path],
    model: QueryPatternDotCenterDetector,
    device: torch.device,
    config: AppConfig,
    template: TemplateData,
    write_diagnostics: bool,
    exported_geometries: list[dict[str, object] | None],
) -> tuple[list[dict[str, object]], dict[str, float]]:
    """Run batched center inference, then apply the selected matcher per frame."""
    if not (len(images_bgr) == len(image_names) == len(output_dirs) == len(exported_geometries)):
        raise ValueError("Batched center-detector inputs must have equal lengths")
    if not images_bgr:
        return [], {"center_preprocess_ms": 0.0, "center_forward_ms": 0.0}
    size = config.ball_roi.standardized_roi_size
    if any(image.shape != (size, size, 3) for image in images_bgr):
        raise ValueError(f"Every center-detector ROI must be {size}x{size} BGR")
    preprocess_start = perf_counter()
    batch_rgb = np.stack([
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1) for image in images_bgr
    ]).astype(np.float32) / 255.0
    preprocess_ms = (perf_counter() - preprocess_start) * 1000.0
    decoded: list[tuple[np.ndarray, ...]] = []
    forward_ms = 0.0
    detector = config.center_detector
    for start in range(0, len(images_bgr), detector.batch_size):
        tensor = torch.from_numpy(batch_rgb[start:start + detector.batch_size]).to(device)
        forward_start = perf_counter()
        with torch.inference_mode():
            output = model(tensor)
            color_prob = output.color_logits.softmax(-1)
            state_prob = output.state_logits.softmax(-1)
            state_ids = state_prob.argmax(-1)
            color_ids = color_prob.argmax(-1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        forward_ms += (perf_counter() - forward_start) * 1000.0
        for item in range(len(tensor)):
            valid_scores = state_prob[item, :, 0]
            keep = (state_ids[item] == 0) & (valid_scores > detector.score_threshold)
            indices = torch.where(keep)[0]
            if len(indices) > detector.max_instances:
                order = valid_scores[indices].argsort(descending=True)[:detector.max_instances]
                indices = indices[order]
            decoded.append((
                output.centers[item, indices].detach().cpu().numpy().astype(np.float32),
                color_ids[item, indices].detach().cpu().numpy().astype(np.int64),
                color_prob[item, indices].detach().cpu().numpy().astype(np.float32),
                valid_scores[indices].detach().cpu().numpy().astype(np.float32),
                indices.detach().cpu().numpy().astype(np.int64),
            ))
    results = [
        _infer_center_frame(
            image, name, output_dir, *prediction, template, config, write_diagnostics, geometry,
        )
        for image, name, output_dir, prediction, geometry in zip(
            images_bgr, image_names, output_dirs, decoded, exported_geometries,
        )
    ]
    return results, {"center_preprocess_ms": preprocess_ms, "center_forward_ms": forward_ms}


def run_center_continuous_group(
    source: FrameSource,
    output_dir: Path,
    model: QueryPatternDotCenterDetector,
    device: torch.device,
    template: TemplateData,
    config: AppConfig,
    camera_path: Path | None,
    frame_diagnostics: bool,
    write_pose_video: bool,
) -> dict[str, object]:
    """Run one group through center detection, matching, and QuateRA fitting."""
    assert source.frames is not None
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_dirs = [output_dir / f"frame_{frame.frame_index:06d}" for frame in source.frames]
    load_start = perf_counter()
    images = [_load_sequence_image(frame) for frame in source.frames]
    image_load_ms = (perf_counter() - load_start) * 1000.0
    results, batch_timing = infer_center_roi_batch(
        images, [frame.image_name for frame in source.frames], frame_dirs,
        model, device, config, template, frame_diagnostics,
        [frame.ball_geometry for frame in source.frames],
    )
    processed: list[ProcessedFrame] = []
    with (output_dir / "frames.jsonl").open("w", encoding="utf-8") as handle:
        for timed, frame_dir, result in zip(source.frames, frame_dirs, results):
            result.update({"frame_index": timed.frame_index, "timestamp_s": timed.timestamp_s, "elapsed_s": timed.elapsed_s})
            handle.write(json.dumps(result, ensure_ascii=False, default=json_default) + "\n")
            processed.append(ProcessedFrame(timed, result, frame_dir, timed.image_path))
    stage_names = sorted({
        name
        for result in results
        for name in result.get("matching_stage_timing_ms", {})
    })
    stage_totals = {
        name: float(sum(float(result.get("matching_stage_timing_ms", {}).get(name, 0.0)) for result in results))
        for name in stage_names
    }
    velocity_start = perf_counter()
    estimate = estimate_angular_velocity(processed, config.angular_velocity, config.seed)
    velocity_ms = (perf_counter() - velocity_start) * 1000.0
    image_ms = image_load_ms + batch_timing["center_preprocess_ms"]
    detector_ms = batch_timing["center_forward_ms"]
    matching_ms = float(sum(stage_totals.values()))
    total_ms = image_ms + detector_ms + matching_ms + velocity_ms
    count = len(processed)
    timing = {
        "image_processing": _time_statistics(image_ms, count),
        "pattern_dot_center_detection": _time_statistics(detector_ms, count),
        "matching": {
            "method": config.matcher.method,
            "stages": {
                name.removesuffix("_ms"): _time_statistics(total, count)
                for name, total in stage_totals.items()
            },
            **_time_statistics(matching_ms, count),
        },
        "angular_velocity_fitting": _time_statistics(velocity_ms, count),
        "group_fps": round(count * 1000.0 / total_ms, 3),
    }
    _write_frame_fit_report(output_dir, processed, estimate)
    _write_angular_velocity_outputs(output_dir, source, processed, estimate, config, camera_path, timing)
    # This is the mandatory qualitative artifact for real-rally groups: it
    # overlays each frame's matched template pose and the all-frame
    # constant-angular-velocity projection in one group-level figure.
    save_group_pose_debug_grid(
        processed, estimate, template.points, output_dir / "matching_projection_group.png"
    )
    if estimate.valid and write_pose_video:
        save_pose_comparison_video(
            processed, estimate, template.points, output_dir / "pose_comparison.mp4", source.frame_rate_hz,
        )
    (output_dir / "timing.json").write_text(
        json.dumps(timing, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8",
    )
    speed_rps = None if estimate.angular_velocity_camera_rad_s is None else float(
        np.linalg.norm(estimate.angular_velocity_camera_rad_s) / (2.0 * np.pi)
    )
    counts = np.asarray([len(result.get("detector_keypoints", [])) for result in results], dtype=np.int32)
    return {
        "group": source.label,
        "matching_backend": config.matcher.method,
        "frame_count": count,
        "valid": estimate.valid,
        "invalid_reason": estimate.invalid_reason,
        "angular_speed_rps": speed_rps,
        "inlier_count": len(estimate.inlier_record_positions),
        "valid_pose_count": int(sum(bool(result.get("valid", False)) for result in results)),
        "instance_detection": {
            "mean_instances_per_frame": float(counts.mean()),
            "min_instances_per_frame": int(counts.min()),
            "max_instances_per_frame": int(counts.max()),
            "frames_below_minimum_observations": int(np.count_nonzero(counts < config.pose.min_observations)),
        },
        "timing": timing,
        "output_dir": output_dir,
    }


__all__ = [
    "infer_center_roi_batch",
    "load_center_template",
    "run_center_continuous_group",
    "summarize_motion_blur_risk",
    "validate_center_video_config",
]

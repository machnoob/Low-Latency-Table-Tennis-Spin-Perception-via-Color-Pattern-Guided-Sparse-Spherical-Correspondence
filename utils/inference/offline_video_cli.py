#!/usr/bin/env python
"""Run Color-State Dot Detector + selectable matching on offline ROI groups."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import shutil
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.inference.config import load_app_config
from utils.inference.angular_velocity import validate_angular_velocity_config
from utils.inference.pattern_matching import (
    MATCHING_METHOD_CHOICES,
    matching_method_metadata,
    matching_output_directory,
    resolve_matching_method,
)
from utils.inference.center_video import (
    load_center_template,
    run_center_continuous_group,
    summarize_motion_blur_risk,
    validate_center_video_config,
)
from utils.inference.roi_sequence import load_pre_grouped_roi_directories
from utils.inference.types import json_default
from utils.inference.video_output import resolve_camera_path
from utils.module.instance_segmentation import load_query_pattern_dot_checkpoint
from utils.project import resolve_project_path
from utils.reproducibility import set_reproducible_seed


LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the offline-group qualitative inference CLI."""
    parser = argparse.ArgumentParser(
        description="Estimate pose and angular velocity independently for every offline group_xxx directory."
    )
    parser.add_argument("--config", type=Path, help="Optional strict YAML overlay for infer_video settings")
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
    parser.add_argument(
        "--valid-threshold", type=float,
        help="Shared Color-State Dot Detector valid-score threshold",
    )
    parser.add_argument(
        "--device",
        help="Color-State Dot Detector device, e.g. cuda:0 (matching remains CPU-bound)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Experiment output root; a method-specific subdirectory is appended",
    )
    return parser


def main() -> None:
    """Resolve resources, execute every offline group, and summarize it."""
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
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
    if args.valid_threshold is not None:
        config.center_detector.score_threshold = args.valid_threshold
    if args.device is not None:
        config.run.device = args.device
    set_reproducible_seed(config.seed)
    validate_center_video_config(config)
    validate_angular_velocity_config(config.angular_velocity)
    group_dir = resolve_project_path(None, config.run.group_dir)
    all_groups = load_pre_grouped_roi_directories(group_dir)
    minimum_group_frames = config.angular_velocity.min_inliers
    groups = [group for group in all_groups if len(group.frames or []) >= minimum_group_frames]
    skipped_groups = [
        {
            "group": group.label,
            "frame_count": len(group.frames or []),
            "reason": f"Offline group has fewer than {minimum_group_frames} frames required for velocity fitting",
        }
        for group in all_groups
        if len(group.frames or []) < minimum_group_frames
    ]
    if not groups:
        raise ValueError(f"No offline group has the required {minimum_group_frames} frames: {group_dir}")
    # Standardized 60x60 ROIs have no camera-calibration dependency. The first
    # source supplies the metadata needed by the shared resolver.
    camera_path = resolve_camera_path(config, groups[0])
    device = torch.device(config.run.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA was requested but is unavailable: {device}")
    template = load_center_template(resolve_project_path(None, config.paths.template), config)
    model = load_query_pattern_dot_checkpoint(
        resolve_project_path(None, config.paths.pattern_dot_center_checkpoint), device,
    )
    output_base = resolve_project_path(args.output_dir, config.run.output_dir)
    output_root = matching_output_directory(output_base, config.matcher.method, config)
    output_root.mkdir(parents=True, exist_ok=True)
    staging_root = output_root / ".staging"
    staging_root.mkdir(exist_ok=True)
    LOGGER.info(
        "Using Color-State Dot Detector + %s checkpoint %s on %s; "
        "processing %d/%d offline groups (%d short groups skipped)",
        config.matcher.method, config.paths.pattern_dot_center_checkpoint, device,
        len(groups), len(all_groups), len(skipped_groups),
    )
    summaries: list[dict[str, object]] = []
    for group in groups:
        staging_dir = staging_root / group.label
        if staging_dir.exists():
            raise FileExistsError(f"Stale staging directory exists; inspect or remove it before rerunning: {staging_dir}")
        summary = run_center_continuous_group(
            group, staging_dir, model, device, template, config, camera_path,
            config.run.frame_diagnostics, config.run.write_pose_video,
        )
        outcome = "success" if bool(summary["valid"]) else "failure"
        final_dir = output_root / outcome / group.label
        if final_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing group output: {final_dir}")
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging_dir), str(final_dir))
        summary["output_dir"] = final_dir
        summaries.append(summary)
    success_count = sum(bool(summary["valid"]) for summary in summaries)
    motion_blur_risk = summarize_motion_blur_risk(summaries)
    (output_root / "groups_summary.json").write_text(json.dumps({
        "source_group_directory": str(group_dir),
        "output_root": str(output_base),
        "output_directory": str(output_root),
        "matcher": matching_method_metadata(config.matcher.method, config),
        "minimum_inliers_for_velocity": config.angular_velocity.min_inliers,
        "minimum_group_frames_for_output": minimum_group_frames,
        "offline_group_count": len(all_groups),
        "processed_group_count": len(groups),
        "successful_group_count": success_count,
        "success_rate": success_count / len(groups),
        "skipped_groups": skipped_groups,
        "motion_blur_risk": motion_blur_risk,
        "groups": summaries,
    }, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")


if __name__ == "__main__":
    main()

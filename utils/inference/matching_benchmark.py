"""Shared CSV metrics for fixed-motor matcher comparisons."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


GROUP_FIELDS = (
    "speed_level", "group_id", "num_frames", "duration_ms", "time_source",
    "estimated_angular_velocity",
    "mean_matched_points", "matching_time_ms", "total_matching_time_ms",
    "gt_angular_velocity", "absolute_error", "relative_error",
    "reprojection_geodesic_error_count", "mean_reprojection_geodesic_error_deg",
    "std_reprojection_geodesic_error_deg", "max_reprojection_geodesic_error_deg",
    "pose_trajectory_error_count", "mean_pose_trajectory_error_deg",
    "std_pose_trajectory_error_deg", "max_pose_trajectory_error_deg",
    "pose_continuity_error_count", "mean_pose_continuity_error_deg",
    "std_pose_continuity_error_deg", "max_pose_continuity_error_deg",
    "angular_velocity_valid", "angular_velocity_failure_reason",
    "mean_original_candidate_count", "mean_retained_candidate_count",
    "mean_graph_edge_count", "mean_pruning_ratio",
    "mean_hungarian_rows", "mean_hungarian_columns",
    "ambiguous_frame_ratio", "refinement_triggered_frame_count", "easy_frame_count",
    "mean_hypotheses_evaluated_per_triggered_frame",
    "mean_easy_frame_runtime_ms", "mean_refinement_frame_runtime_ms",
    "mean_assignment_hypotheses_evaluated",
    "mean_assignment_hypotheses_per_frame", "mean_ambiguous_frame_runtime_ms",
)

SPEED_FIELDS = (
    "speed_level", "num_groups", "valid_angular_velocity_groups",
    "mean_estimated_angular_velocity", "std_estimated_angular_velocity",
    "mean_matched_points",
    "mean_matching_time_ms", "std_matching_time_ms", "gt_angular_velocity",
    "absolute_error", "relative_error",
    "mean_reprojection_geodesic_error_deg", "std_reprojection_geodesic_error_deg",
    "mean_pose_trajectory_error_deg", "std_pose_trajectory_error_deg",
    "mean_pose_continuity_error_deg", "std_pose_continuity_error_deg",
    "mean_original_candidate_count", "mean_retained_candidate_count",
    "mean_graph_edge_count", "mean_pruning_ratio",
    "mean_hungarian_rows", "mean_hungarian_columns",
    "ambiguous_frame_ratio", "refinement_triggered_frame_count",
    "mean_hypotheses_evaluated_per_triggered_frame",
    "mean_easy_frame_runtime_ms", "mean_refinement_frame_runtime_ms",
    "mean_assignment_hypotheses_evaluated",
    "mean_assignment_hypotheses_per_frame", "mean_ambiguous_frame_runtime_ms",
)


def _mean(values: list[float]) -> float | None:
    return None if not values else float(np.mean(values))


def _std(values: list[float]) -> float | None:
    return None if not values else float(np.std(values))


def summarize_speeds(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Aggregate the common group-level metrics independently per motor speed."""
    output: list[dict[str, object]] = []
    for speed_level in sorted({str(row["speed_level"]) for row in rows}):
        selected = [row for row in rows if row["speed_level"] == speed_level]
        velocities = [
            float(row["estimated_angular_velocity"])
            for row in selected
            if row["estimated_angular_velocity"] is not None
        ]
        matching_times = [float(row["matching_time_ms"]) for row in selected]
        gt_values = [
            float(row["gt_angular_velocity"])
            for row in selected
            if row["gt_angular_velocity"] is not None
        ]
        gt = None if not gt_values else gt_values[0]
        mean_velocity = _mean(velocities)
        absolute_error = (
            None if gt is None or mean_velocity is None else abs(mean_velocity - gt)
        )
        def metric_values(field: str) -> list[float]:
            return [
                float(row[field]) for row in selected
                if row.get(field) is not None
            ]

        reprojection = metric_values("mean_reprojection_geodesic_error_deg")
        trajectory = metric_values("mean_pose_trajectory_error_deg")
        continuity = metric_values("mean_pose_continuity_error_deg")
        original_candidates = metric_values("mean_original_candidate_count")
        retained_candidates = metric_values("mean_retained_candidate_count")
        graph_edges = metric_values("mean_graph_edge_count")
        pruning_ratios = metric_values("mean_pruning_ratio")
        hungarian_rows = metric_values("mean_hungarian_rows")
        hungarian_columns = metric_values("mean_hungarian_columns")
        ambiguous_ratios = metric_values("ambiguous_frame_ratio")
        triggered_count = sum(
            int(float(row["refinement_triggered_frame_count"]))
            for row in selected
            if row.get("refinement_triggered_frame_count") is not None
        )
        easy_count = sum(
            int(float(row["easy_frame_count"]))
            for row in selected
            if row.get("easy_frame_count") is not None
        )
        def weighted_optional(field: str, count_field: str, total_count: int) -> float | None:
            if total_count <= 0:
                return None
            return float(sum(
                float(row[field]) * int(float(row[count_field]))
                for row in selected
                if row.get(field) is not None and row.get(count_field) is not None
            ) / total_count)
        output.append({
            "speed_level": speed_level,
            "num_groups": len(selected),
            "valid_angular_velocity_groups": len(velocities),
            "mean_estimated_angular_velocity": mean_velocity,
            "std_estimated_angular_velocity": _std(velocities),
            "mean_matched_points": float(np.mean([
                float(row["mean_matched_points"]) for row in selected
            ])),
            "mean_matching_time_ms": _mean(matching_times),
            "std_matching_time_ms": _std(matching_times),
            "gt_angular_velocity": gt,
            "absolute_error": absolute_error,
            "relative_error": (
                None if absolute_error is None or gt == 0
                else absolute_error / abs(gt)
            ),
            "mean_reprojection_geodesic_error_deg": _mean(reprojection),
            "std_reprojection_geodesic_error_deg": _std(reprojection),
            "mean_pose_trajectory_error_deg": _mean(trajectory),
            "std_pose_trajectory_error_deg": _std(trajectory),
            "mean_pose_continuity_error_deg": _mean(continuity),
            "std_pose_continuity_error_deg": _std(continuity),
            "mean_original_candidate_count": _mean(original_candidates),
            "mean_retained_candidate_count": _mean(retained_candidates),
            "mean_graph_edge_count": _mean(graph_edges),
            "mean_pruning_ratio": _mean(pruning_ratios),
            "mean_hungarian_rows": _mean(hungarian_rows),
            "mean_hungarian_columns": _mean(hungarian_columns),
            "ambiguous_frame_ratio": _mean(ambiguous_ratios),
            "refinement_triggered_frame_count": triggered_count,
            "mean_hypotheses_evaluated_per_triggered_frame": weighted_optional(
                "mean_hypotheses_evaluated_per_triggered_frame",
                "refinement_triggered_frame_count", triggered_count,
            ),
            "mean_easy_frame_runtime_ms": weighted_optional(
                "mean_easy_frame_runtime_ms", "easy_frame_count", easy_count,
            ),
            "mean_refinement_frame_runtime_ms": weighted_optional(
                "mean_refinement_frame_runtime_ms",
                "refinement_triggered_frame_count", triggered_count,
            ),
            "mean_assignment_hypotheses_evaluated": weighted_optional(
                "mean_assignment_hypotheses_evaluated",
                "refinement_triggered_frame_count", triggered_count,
            ),
            "mean_assignment_hypotheses_per_frame": _mean(
                metric_values("mean_assignment_hypotheses_per_frame")
            ),
            "mean_ambiguous_frame_runtime_ms": weighted_optional(
                "mean_ambiguous_frame_runtime_ms",
                "refinement_triggered_frame_count", triggered_count,
            ),
        })
    return output


def write_csv(
    path: Path,
    rows: list[dict[str, object]],
    fieldnames: tuple[str, ...] | list[str],
) -> None:
    """Write stable experiment tables while ignoring diagnostic-only fields."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_benchmark_tables(
    output_dir: Path,
    rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Write the common group and speed tables and return the speed rows."""
    write_csv(output_dir / "group_results.csv", rows, GROUP_FIELDS)
    speed_rows = summarize_speeds(rows)
    write_csv(output_dir / "speed_summary.csv", speed_rows, SPEED_FIELDS)
    return speed_rows


__all__ = [
    "GROUP_FIELDS",
    "SPEED_FIELDS",
    "summarize_speeds",
    "write_benchmark_tables",
    "write_csv",
]

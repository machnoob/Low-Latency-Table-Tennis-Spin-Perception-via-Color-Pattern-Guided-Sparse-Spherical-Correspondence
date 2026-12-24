"""Strict fixed-template serialization."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from utils.math.geometry import normalize_vectors, pairwise_geodesic_distance
from utils.pattern_contract import PATTERN_COLOR_COUNT, PATTERN_POINT_COUNT


@dataclass
class TemplateData:
    points: np.ndarray
    color_ids: np.ndarray
    point_ids: np.ndarray
    color_names: np.ndarray
    pairwise_geodesic: np.ndarray
    knn_indices: np.ndarray
    metadata: dict[str, Any]


def create_template_data(
    points: np.ndarray,
    color_ids: np.ndarray,
    point_ids: np.ndarray,
    color_names: np.ndarray,
    k_neighbors: int = 4,
    expected_points: int = PATTERN_POINT_COUNT,
    expected_colors: int = PATTERN_COLOR_COUNT,
    metadata: dict[str, Any] | None = None,
) -> TemplateData:
    points = normalize_vectors(np.asarray(points, float))
    color_ids = np.asarray(color_ids, int)
    point_ids = np.asarray(point_ids)
    color_names = np.asarray(color_names).astype(str)
    if len(points) != expected_points:
        raise ValueError(f"Template must contain exactly {expected_points} points, got {len(points)}")
    if color_ids.shape != (expected_points,) or point_ids.shape != (expected_points,) or color_names.shape != (expected_points,):
        raise ValueError("color_ids, point_ids, and color_names must have one entry per point")
    if np.any((color_ids < 0) | (color_ids >= expected_colors)):
        raise ValueError(f"color_id must be in [0,{expected_colors - 1}]")
    if len(np.unique(point_ids)) != expected_points:
        raise ValueError("point_id values must be unique")
    distances = pairwise_geodesic_distance(points)
    off_diagonal = distances.copy()
    np.fill_diagonal(off_diagonal, np.inf)
    if np.min(off_diagonal) < 1e-5:
        raise ValueError("Template contains duplicate or nearly duplicate points")
    k = min(k_neighbors, expected_points - 1)
    knn = np.argsort(distances, axis=1)[:, 1 : k + 1]
    return TemplateData(points, color_ids, point_ids, color_names, distances, knn, metadata or {})


def save_template(template: TemplateData, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, points=template.points, color_ids=template.color_ids, point_ids=template.point_ids,
        color_names=template.color_names.astype(str), pairwise_geodesic=template.pairwise_geodesic,
        knn_indices=template.knn_indices, metadata=np.asarray(json.dumps(template.metadata, ensure_ascii=False)),
    )


def load_template(
    path: str | Path,
    expected_points: int = PATTERN_POINT_COUNT,
    expected_colors: int = PATTERN_COLOR_COUNT,
) -> TemplateData:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Fixed SpinDOE template not found: {path}. Run "
            "python -m experiment.template.prepare_template with the real "
            f"{expected_points}-point coordinates and assigned colors."
        )
    with np.load(path, allow_pickle=False) as data:
        required = {"points", "color_ids", "point_ids", "pairwise_geodesic", "knn_indices"}
        if missing := required - set(data.files):
            raise ValueError(f"Template {path} lacks arrays: {sorted(missing)}")
        points, colors, ids = data["points"], data["color_ids"], data["point_ids"]
        names = data["color_names"] if "color_names" in data else np.asarray([str(v) for v in colors])
        metadata = json.loads(str(data["metadata"])) if "metadata" in data else {}
        stored_distances = np.asarray(data["pairwise_geodesic"], dtype=float)
        template = create_template_data(points, colors, ids, names, data["knn_indices"].shape[1], expected_points, expected_colors, metadata)
    if stored_distances.shape != (expected_points, expected_points) or not np.allclose(template.pairwise_geodesic, stored_distances, atol=1e-8):
        raise ValueError("Stored template distance matrix is inconsistent with points")
    return template

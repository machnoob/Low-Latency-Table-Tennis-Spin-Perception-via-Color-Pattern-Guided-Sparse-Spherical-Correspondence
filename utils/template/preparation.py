#!/usr/bin/env python
"""Validate real fixed SpinDOE coordinates and assigned colors into NPZ."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from utils.io.serialization import create_template_data, save_template
from utils.pattern_contract import PATTERN_COLOR_COUNT, PATTERN_POINT_COUNT, PATTERN_TEMPLATE_PATH
from utils.project import ROOT


def load_source(path: Path, colors_path: Path | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"point_id", "x", "y", "z", "color_id", "color_name"}
            if reader.fieldnames is not None and required.issubset(reader.fieldnames):
                rows = list(reader)
                points = np.asarray([[r["x"], r["y"], r["z"]] for r in rows], float)
                return points, np.asarray([r["color_id"] for r in rows], int), np.asarray([r["point_id"] for r in rows]), np.asarray([r["color_name"] for r in rows])
            coordinate_columns = ("x", "y", "z")
            coordinate_required = {"point_id", *coordinate_columns}
            if reader.fieldnames is not None and not coordinate_required.issubset(reader.fieldnames):
                cad_columns = ("cad_final_x", "cad_final_y", "cad_final_z")
                cad_required = {"point_id", *cad_columns}
                if cad_required.issubset(reader.fieldnames):
                    coordinate_columns = cad_columns
                    coordinate_required = cad_required
            if reader.fieldnames is not None and coordinate_required.issubset(reader.fieldnames):
                coordinate_rows = list(reader)
                if colors_path is None:
                    raise ValueError("Coordinate CSV with point_id,x,y,z requires --labels")
                with colors_path.open(encoding="utf-8-sig", newline="") as labels_handle:
                    label_rows = list(csv.DictReader(labels_handle))
                label_required = {"point_id", "color_id", "color_name"}
                if not label_rows or label_required - label_rows[0].keys():
                    raise ValueError("--labels CSV must contain point_id,color_id,color_name")
                labels_by_id = {row["point_id"]: row for row in label_rows}
                point_ids = [row["point_id"] for row in coordinate_rows]
                if len(set(point_ids)) != len(point_ids) or set(labels_by_id) != set(point_ids):
                    raise ValueError("Coordinate and label CSVs must contain the same unique point_id values")
                ordered_labels = [labels_by_id[point_id] for point_id in point_ids]
                points = np.asarray([[row[axis] for axis in coordinate_columns] for row in coordinate_rows], float)
                return (
                    points,
                    np.asarray([row["color_id"] for row in ordered_labels], int),
                    np.asarray(point_ids),
                    np.asarray([row["color_name"] for row in ordered_labels]),
                )
        if colors_path is None:
            raise ValueError(f"Template CSV needs columns {sorted(required)}, or a headerless xyz CSV plus --labels")
        points = np.loadtxt(path, delimiter=",", dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Headerless coordinate CSV must contain exactly x,y,z columns")
        with colors_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        label_required = {"point_id", "color_id", "color_name"}
        if not rows or label_required - rows[0].keys() or len(rows) != len(points):
            raise ValueError("--labels CSV must contain one point_id,color_id,color_name row per coordinate")
        return points, np.asarray([r["color_id"] for r in rows], int), np.asarray([r["point_id"] for r in rows]), np.asarray([r["color_name"] for r in rows])
    if path.suffix.lower() == ".npy":
        points = np.load(path, allow_pickle=False)
        if colors_path is None:
            raise ValueError("Plain NPY contains only coordinates; pass --labels CSV with point_id,color_id,color_name")
        with colors_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        required = {"point_id", "color_id", "color_name"}
        if not rows or required - rows[0].keys() or len(rows) != len(points):
            raise ValueError("--labels CSV must contain one point_id,color_id,color_name row per coordinate")
        return points, np.asarray([r["color_id"] for r in rows], int), np.asarray([r["point_id"] for r in rows]), np.asarray([r["color_name"] for r in rows])
    raise ValueError("Template source must be .csv or .npy")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--labels", type=Path, help="Required for plain NPY or headerless xyz CSV coordinates")
    parser.add_argument("--output", type=Path, default=ROOT / PATTERN_TEMPLATE_PATH)
    parser.add_argument("--num-points", type=int, default=PATTERN_POINT_COUNT)
    parser.add_argument("--num-colors", type=int, default=PATTERN_COLOR_COUNT)
    parser.add_argument("--knn", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    points, colors, ids, names = load_source(args.input, args.labels)
    template = create_template_data(
        points,
        colors,
        ids,
        names,
        args.knn,
        expected_points=args.num_points,
        expected_colors=args.num_colors,
        metadata={"source": str(args.input), "fixed_points": True, "fixed_colors": True},
    )
    save_template(template, args.output)
    summary = {"output": str(args.output), "points": len(template.points), "color_counts": np.bincount(template.color_ids, minlength=args.num_colors).tolist()}
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("Saved validated fixed template to %s", args.output)


if __name__ == "__main__":
    main()

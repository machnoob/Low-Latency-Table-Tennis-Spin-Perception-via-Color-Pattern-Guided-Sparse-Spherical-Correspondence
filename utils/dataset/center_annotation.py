"""Validation and loading helpers for Pattern Dot center annotations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Fixed network/template order: 0=black, 1=pink, 2=yellow, 3=green.
# ``red`` and ``partial`` are accepted only when reading historical annotations.
CENTER_COLOR_NAMES = ("black", "pink", "yellow", "green")
CENTER_COLOR_ALIASES = {"red": "pink"}
CENTER_STATES = ("valid", "uncertain")
CENTER_STATE_ALIASES = {"partial": "uncertain"}
ANNOTATION_STATUSES = ("preannotated", "manual")
CENTER_ANNOTATION_SCHEMA_VERSION = 3


def _finite_pair(value: Any, field: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field} must be a two-element coordinate")
    pair = [float(value[0]), float(value[1])]
    if not all(map(lambda item: item == item and abs(item) != float("inf"), pair)):
        raise ValueError(f"{field} must contain finite numbers")
    return pair


def validate_dot(dot: dict[str, Any], source: str = "dot") -> dict[str, Any]:
    """Normalize one dot while enforcing the valid/uncertain contract."""
    required = {"center_xy", "color", "state"}
    missing = required - dot.keys()
    if missing:
        raise ValueError(f"{source} lacks fields: {sorted(missing)}")
    color = CENTER_COLOR_ALIASES.get(str(dot["color"]).lower(), str(dot["color"]).lower())
    raw_state = str(dot["state"]).lower()
    state = CENTER_STATE_ALIASES.get(raw_state, raw_state)
    if state not in CENTER_STATES:
        raise ValueError(f"{source}.state must be one of {CENTER_STATES}, got {state!r}")
    if state == "valid" and color not in CENTER_COLOR_NAMES:
        raise ValueError(f"{source}.color must be one of {CENTER_COLOR_NAMES}, got {color!r}")
    if state == "uncertain":
        color = "unknown"
    return {
        "center_xy": _finite_pair(dot["center_xy"], f"{source}.center_xy"),
        "color": color,
        "state": state,
    }


def validate_center_record(record: dict[str, Any], source: str = "annotation") -> dict[str, Any]:
    """Validate a single image annotation and return a JSON-safe normalized copy."""
    if not isinstance(record, dict):
        raise ValueError(f"{source} must be an object")
    image = record.get("image")
    if not isinstance(image, str) or not image:
        raise ValueError(f"{source}.image must be a non-empty string")
    dots = record.get("dots")
    if not isinstance(dots, list):
        raise ValueError(f"{source}.dots must be a list")
    skip_training = record.get("skip_training", False)
    if not isinstance(skip_training, bool):
        raise ValueError(f"{source}.skip_training must be a boolean")
    normalized = {
        "schema_version": CENTER_ANNOTATION_SCHEMA_VERSION,
        "image": image,
        "dots": [validate_dot(dot, f"{source}.dots[{index}]") for index, dot in enumerate(dots)],
        "skip_training": skip_training,
    }
    if "annotation_status" in record:
        annotation_status = str(record["annotation_status"]).lower()
        if annotation_status not in ANNOTATION_STATUSES:
            raise ValueError(f"{source}.annotation_status must be one of {ANNOTATION_STATUSES}")
        normalized["annotation_status"] = annotation_status
    for key in ("timestamp_s", "ball_geometry", "partial_radius_ratio"):
        if key in record:
            normalized[key] = record[key]
    return normalized


def load_center_annotations(path: str | Path) -> list[dict[str, Any]]:
    """Load JSON/JSONL center annotations and validate every record."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Center annotation file not found: {path}")
    if path.suffix.lower() == ".jsonl":
        raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    elif path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            raw = payload
        elif isinstance(payload, dict) and "dots" in payload:
            raw = [payload]
        else:
            raw = payload.get("annotations", [])
    else:
        raise ValueError("Center annotations must be .json or .jsonl")
    if not raw:
        raise ValueError(f"No center annotations in {path}")
    return [validate_center_record(record, f"{path}:{index + 1}") for index, record in enumerate(raw)]


def save_center_annotations(records: list[dict[str, Any]], path: str | Path) -> None:
    """Write a validated center annotation collection."""
    normalized = [validate_center_record(record, f"record[{index}]") for index, record in enumerate(records)]
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({"schema_version": CENTER_ANNOTATION_SCHEMA_VERSION, "annotations": normalized}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


__all__ = ["ANNOTATION_STATUSES", "CENTER_ANNOTATION_SCHEMA_VERSION", "CENTER_COLOR_NAMES", "CENTER_STATES", "load_center_annotations", "save_center_annotations", "validate_center_record", "validate_dot"]

"""Timestamped ROI discovery and offline ROI-group loading."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from .types import FrameSource, TimedFrame
from utils.project import ROOT
from utils.io.camera_timing import CAMERA_TIME_SOURCE, camera_elapsed_seconds, require_camera_time


LOGGER = logging.getLogger(__name__)


def _finite_pair(value: object, field: str, metadata_path: Path) -> tuple[float, float]:
    """Read a finite two-dimensional coordinate from one ROI sidecar."""
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (2,) or not np.isfinite(array).all():
        raise ValueError(f"Invalid {field} in {metadata_path}")
    return float(array[0]), float(array[1])


def _load_group_roi_geometry(image_path: Path) -> dict[str, object]:
    """Load the exported YOLO-seg circle in standardized-ROI coordinates.

    Older symlink groups did not link their JSON sidecars.  Resolving the PNG
    first preserves compatibility with those groups without returning to the
    old fixed-radius inference path.  Copy-mode legacy groups must be rebuilt.
    """
    candidates = (image_path.with_suffix(".json"), image_path.resolve().with_suffix(".json"))
    metadata_path = next((path for path in candidates if path.is_file()), None)
    if metadata_path is None:
        raise FileNotFoundError(
            f"YOLO-seg ROI geometry sidecar is missing for {image_path}. "
            "Rebuild groups with experiment/dataset/group_complete_rois.py; "
            "if the source complete_rois JSON is also absent, re-export the ROIs."
        )
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        roi = metadata["roi_geometry"]
        source = metadata["ball_geometry"]
        center_xy = _finite_pair(roi["center_xy"], "roi_geometry.center_xy", metadata_path)
        radius_px = float(roi["radius_px"])
        source_center_xy = _finite_pair(
            source["center_xy_full"], "ball_geometry.center_xy_full", metadata_path,
        )
        source_radius_px = float(source["radius_px_full"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid YOLO-seg ROI geometry in {metadata_path}") from error
    if not np.isfinite(radius_px) or radius_px <= 0.0:
        raise ValueError(f"Invalid roi_geometry.radius_px in {metadata_path}")
    if not np.isfinite(source_radius_px) or source_radius_px <= 0.0:
        raise ValueError(f"Invalid ball_geometry.radius_px_full in {metadata_path}")
    yolo = metadata.get("yolo")
    return {
        "roi_ball_center_xy": center_xy,
        "roi_ball_radius_px": radius_px,
        "roi_padding": float(roi.get("padding", np.nan)),
        "roi_size_px": int(roi.get("size_px", 0)),
        "source_yolo_seg_center_xy_full": source_center_xy,
        "source_yolo_seg_radius_px_full": source_radius_px,
        "yolo_confidence": None if not isinstance(yolo, dict) else yolo.get("confidence"),
        "mask_circle_fit_rms_px": source.get("mask_circle_fit_rms_px"),
        "mask_circle_area_ratio": source.get("mask_circle_area_ratio"),
        "source_to_roi_affine": roi.get("source_to_roi_affine"),
        "geometry_source": "yolo_seg_mask_circle_fit" if isinstance(yolo, dict) else "exported_circle",
        "metadata_path": str(metadata_path),
    }

def _select_metadata(sequence_dir: Path, sequence_timestamp: str | None) -> Path:
    """Resolve an explicit or most-recent capture metadata JSON in a directory."""

    if sequence_timestamp is not None:
        metadata_path = sequence_dir / f"metadata_{sequence_timestamp}.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Sequence metadata not found: {metadata_path}")
        return metadata_path
    candidates = list(sequence_dir.glob("metadata_*.json"))
    if not candidates:
        raise FileNotFoundError(f"No metadata_*.json files found in {sequence_dir}")
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


def load_hikrobot_sequence(
    sequence_dir: Path,
    sequence_timestamp: str | None,
) -> FrameSource:
    """Read one captured HIKROBOT burst in CSV order with its measured times."""

    metadata_path = _select_metadata(sequence_dir, sequence_timestamp)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    require_camera_time(metadata, metadata_path)
    sequence_id = str(metadata.get("sequence_id", metadata.get("sequence_timestamp_s", "")))
    if not sequence_id:
        raise ValueError(f"Missing sequence_timestamp_s in {metadata_path}")
    csv_path = metadata_path.with_name(f"frames_{sequence_id}.csv")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Frame timestamp CSV not found: {csv_path}")
    frame_directory = metadata_path.parent / str(metadata.get("frame_directory", "frames"))
    if not frame_directory.is_dir():
        raise FileNotFoundError(f"Frame directory not found: {frame_directory}")

    frames: list[TimedFrame] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"frame_index", "timestamp_s", "elapsed_s", "filename"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{csv_path} must contain {sorted(required)}")
        rows = list(reader)
        elapsed = camera_elapsed_seconds((row["timestamp_s"] for row in rows), csv_path)
        for row, elapsed_s in zip(rows, elapsed):
            index = int(row["frame_index"])
            filename = Path(row["filename"])
            if filename.name != str(filename):
                raise ValueError(f"Frame filename must be a basename, got {filename}")
            image_path = frame_directory / filename
            if not image_path.is_file():
                raise FileNotFoundError(f"Frame listed by CSV is missing: {image_path}")
            frames.append(
                TimedFrame(
                    index,
                    row["timestamp_s"],
                    elapsed_s,
                    image_path,
                    str(image_path),
                )
            )
    frames.sort(key=lambda frame: frame.frame_index)
    if len(frames) < 2:
        raise ValueError(f"Need at least two frames in {csv_path}")
    indexes = np.asarray([frame.frame_index for frame in frames])
    elapsed_s = np.asarray([frame.elapsed_s for frame in frames])
    if np.any(np.diff(indexes) <= 0) or np.any(np.diff(elapsed_s) <= 0.0):
        raise ValueError("Sequence frame indexes and elapsed_s values must be strictly increasing")
    measured_rate = (len(frames) - 1) / (elapsed_s[-1] - elapsed_s[0])
    frame_rate = float(metadata.get("measured_frame_rate_hz", measured_rate))
    if not np.isfinite(frame_rate) or frame_rate <= 0.0:
        frame_rate = float(measured_rate)

    calibration_path = None
    calibration_copy = metadata.get("calibration_copy")
    if calibration_copy:
        candidate = metadata_path.parent / str(calibration_copy)
        if candidate.is_file():
            calibration_path = candidate
    if calibration_path is None and metadata.get("calibration_source"):
        candidate = Path(str(metadata["calibration_source"]))
        if candidate.is_file():
            calibration_path = candidate
    return FrameSource(
        "hikrobot_sequence",
        f"hikrobot_{sequence_id}",
        frame_rate,
        frames,
        metadata_path,
        metadata,
        calibration_path,
    )


def load_standardized_roi_directory(roi_dir: Path, min_frames: int = 2) -> FrameSource:
    """Create a time-ordered source from 60px ROI PNG timestamp filenames."""
    if not roi_dir.is_dir():
        raise FileNotFoundError(f"Standardized ROI directory not found: {roi_dir}")
    candidates: list[tuple[float, Path]] = []
    geometries = {}
    for path in roi_dir.iterdir():
        if path.suffix.lower() != ".png":
            continue
        try:
            candidates.append((float(path.stem), path))
        except ValueError:
            continue
        sidecar_path = path.with_suffix(".json")
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        require_camera_time(sidecar, sidecar_path)
        if float(sidecar["timestamp_s"]) != candidates[-1][0]:
            raise ValueError(f"ROI filename and camera timestamp disagree: {sidecar_path}")
        if "roi_geometry" in sidecar:
            geometries[path] = _load_group_roi_geometry(path)
    candidates.sort(key=lambda item: item[0])
    if min_frames < 1:
        raise ValueError("min_frames must be positive")
    if len(candidates) < min_frames:
        raise ValueError(f"Need at least {min_frames} timestamp-named ROI PNGs in {roi_dir}")
    timestamps = np.asarray([value for value, _ in candidates], dtype=np.float64)
    if not np.all(np.isfinite(timestamps)) or np.any(np.diff(timestamps) <= 0.0):
        raise ValueError("ROI PNG timestamp stems must be finite and strictly increasing")
    elapsed = camera_elapsed_seconds((path.stem for _, path in candidates), roi_dir)
    frames = [
        TimedFrame(index, f"{timestamp:.9f}", float(delta), path, str(path),
                   ball_geometry=geometries.get(path))
        for index, ((timestamp, path), delta) in enumerate(zip(candidates, elapsed))
    ]
    rate = (len(frames) - 1) / float(elapsed[-1]) if len(frames) > 1 else 180.0
    return FrameSource(
        "standardized_roi_directory",
        roi_dir.parent.name + "_" + roi_dir.name,
        rate,
        frames,
        metadata={"image_space": "standardized_ball_roi_bgr", "roi_directory": str(roi_dir), "time_source": CAMERA_TIME_SOURCE},
    )


def _resolve_manifest_frame_path(value: object, manifest_path: Path) -> Path:
    path = Path(str(value))
    path = path if path.is_absolute() else ROOT / path
    if path.suffix.lower() != ".png" or not path.is_file():
        raise FileNotFoundError(f"Sliding-window ROI is missing: {path} ({manifest_path})")
    return path


def _load_sliding_window_manifest(manifest_path: Path) -> list[FrameSource]:
    """Load shared K=15 real-rally windows without copying overlapping ROIs."""
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        windows = payload["windows"]
        window_size = int(payload["window_size"])
        stride = int(payload["stride"])
        frame_rate_hz = float(payload["frame_rate_hz"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid sliding-window manifest: {manifest_path}") from error
    if payload.get("format") != "real_rally_present_complete_sliding_windows_v1":
        raise ValueError(f"Unsupported real-rally manifest format: {manifest_path}")
    require_camera_time(payload, manifest_path)
    if window_size != 15 or stride != 1:
        raise ValueError(f"Formal real-rally windows must use K=15, stride=1: {manifest_path}")
    if not np.isfinite(frame_rate_hz) or frame_rate_hz <= 0.0 or not isinstance(windows, list):
        raise ValueError(f"Invalid window parameters in {manifest_path}")

    sources: list[FrameSource] = []
    seen_ids: set[str] = set()
    starts_by_segment: dict[str, list[int]] = {}
    for window in windows:
        try:
            window_id = str(window["window_id"])
            session = str(window["session"])
            segment_id = str(window["segment_id"])
            camera_numbers = [int(value) for value in window["camera_frame_numbers"]]
            timestamps = [float(value) for value in window["timestamps"]]
            paths = [
                _resolve_manifest_frame_path(value, manifest_path)
                for value in window["frame_paths"]
            ]
            num_frames = int(window["num_frames"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid window entry in {manifest_path}") from error
        if window_id in seen_ids or session not in {"G", "H"}:
            raise ValueError(f"Duplicate/invalid window identity in {manifest_path}: {window_id}")
        seen_ids.add(window_id)
        if num_frames != window_size or not (
            len(camera_numbers) == len(timestamps) == len(paths) == window_size
        ):
            raise ValueError(f"Window {window_id} does not contain exactly {window_size} frames")
        if any(b != a + 1 for a, b in zip(camera_numbers, camera_numbers[1:])):
            raise ValueError(f"Window {window_id} crosses a camera-frame discontinuity")
        timestamp_gaps = np.diff(np.asarray(timestamps, dtype=np.float64))
        camera_elapsed = camera_elapsed_seconds(timestamps, manifest_path)
        maximum_gap_s = 1.2 / frame_rate_hz
        if np.any(timestamp_gaps <= 0.0) or np.any(timestamp_gaps > maximum_gap_s + 1e-12):
            raise ValueError(f"Window {window_id} crosses a timestamp discontinuity")
        starts_by_segment.setdefault(segment_id, []).append(camera_numbers[0])
        frames = [
            TimedFrame(
                frame_index=camera_number,
                timestamp_s=f"{timestamp:.9f}",
                elapsed_s=elapsed_s,
                image_path=path,
                image_name=path.name,
                ball_geometry=_load_group_roi_geometry(path),
            )
            for camera_number, timestamp, path, elapsed_s in zip(camera_numbers, timestamps, paths, camera_elapsed)
        ]
        sources.append(FrameSource(
            "real_rally_sliding_window",
            window_id,
            frame_rate_hz,
            frames,
            manifest_path,
            {
                "image_space": "standardized_ball_roi_bgr",
                "pre_grouped": True,
                "shared_window_manifest": str(manifest_path),
                "session": session,
                "segment_id": segment_id,
                "window_size": window_size,
                "stride": stride,
                "time_source": CAMERA_TIME_SOURCE,
                "source_timestamps_s": timestamps,
            },
            None,
        ))
    for segment_id, starts in starts_by_segment.items():
        if any(later != earlier + stride for earlier, later in zip(starts, starts[1:])):
            raise ValueError(f"Sliding-window starts are not stride-1 in {segment_id}")
    if not sources:
        raise ValueError(f"No formal K=15 windows found in {manifest_path}")
    return sources


def load_pre_grouped_roi_directories(group_dir: Path) -> list[FrameSource]:
    """Load real-rally groups using measured camera timestamps in frames.csv."""
    if not group_dir.is_dir():
        raise FileNotFoundError(f"ROI group directory not found: {group_dir}")
    sliding_manifest = group_dir / "windows_manifest.json"
    if sliding_manifest.is_file():
        return _load_sliding_window_manifest(sliding_manifest)
    directories = sorted(path for path in group_dir.iterdir() if path.is_dir() and path.name.startswith("group_"))
    if not directories:
        raise ValueError(f"No group_* directories found in {group_dir}")
    manifest_path = group_dir / "groups_manifest.json"
    frame_rate_hz = 180.0
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        require_camera_time(manifest, manifest_path)
        frame_rate_hz = float(manifest.get("frame_rate_hz", frame_rate_hz))
    if not np.isfinite(frame_rate_hz) or frame_rate_hz <= 0.0:
        raise ValueError(f"Invalid frame_rate_hz in {manifest_path}")

    sources: list[FrameSource] = []
    for directory in directories:
        csv_path = directory / "frames.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Camera-frame group manifest is missing: {csv_path}. "
                "Recreate groups with experiment/dataset/group_complete_rois.py."
            )
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"order", "filename", "camera_frame_number", "source_timestamp_s"}
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ValueError(
                    f"{csv_path} must contain {sorted(required)}; recreate camera-frame groups."
                )
            rows = list(reader)
        if not rows:
            raise ValueError(f"No ROI rows in {csv_path}")
        camera_numbers: list[int] = []
        paths: list[Path] = []
        source_timestamps: list[str] = []
        for expected_order, row in enumerate(rows):
            require_camera_time(row, csv_path)
            if int(row["order"]) != expected_order:
                raise ValueError(f"Non-contiguous order in {csv_path}")
            filename = Path(str(row["filename"]))
            if filename.name != str(filename) or filename.suffix.lower() != ".png":
                raise ValueError(f"Invalid ROI filename in {csv_path}: {filename}")
            path = directory / filename
            if not path.is_file():
                raise FileNotFoundError(f"Grouped ROI is missing: {path}")
            camera_numbers.append(int(row["camera_frame_number"]))
            paths.append(path)
            source_timestamps.append(str(row["source_timestamp_s"]))
        if any(later != earlier + 1 for earlier, later in zip(camera_numbers, camera_numbers[1:])):
            raise ValueError(f"Camera frame numbers are not consecutive in {csv_path}")
        first_camera_number = camera_numbers[0]
        camera_elapsed = camera_elapsed_seconds(source_timestamps, csv_path)
        frames = [
            TimedFrame(
                frame_index=camera_number,
                timestamp_s=source_timestamp,
                elapsed_s=elapsed_s,
                image_path=path,
                image_name=path.name,
                ball_geometry=_load_group_roi_geometry(path),
            )
            for camera_number, path, source_timestamp, elapsed_s in zip(camera_numbers, paths, source_timestamps, camera_elapsed)
        ]
        metadata = {
            "image_space": "standardized_ball_roi_bgr",
            "group_directory": str(directory),
            "pre_grouped": True,
            "time_source": CAMERA_TIME_SOURCE,
            "camera_frame_start": first_camera_number,
            "camera_frame_end": camera_numbers[-1],
            "source_timestamps_s": source_timestamps,
        }
        sources.append(FrameSource(
            "pre_grouped_complete_roi", directory.name, frame_rate_hz, frames,
            None, metadata, None,
        ))
    return sources


def split_time_continuous_groups(
    source: FrameSource,
    max_gap_factor: float,
    min_group_frames: int,
) -> tuple[list[FrameSource], list[dict[str, object]]]:
    """Split timestamped ROIs into valid continuous spin-event groups.

    Directory order is never used as a temporal criterion.  The nominal frame
    interval is estimated from the median timestamp difference, and a gap above
    ``max_gap_factor * nominal_interval`` starts a new group.  Groups shorter
    than ``min_group_frames`` cannot support the angular-velocity solver and
    are deliberately discarded without model inference.
    """
    if source.frames is None or min_group_frames < 2 or max_gap_factor <= 1.0:
        raise ValueError("Need source frames, >=2 minimum group frames, and max_gap_factor > 1")
    frames = source.frames
    times = np.asarray([frame.elapsed_s for frame in frames], dtype=np.float64)
    intervals = np.diff(times)
    nominal_interval = float(np.median(intervals))
    if nominal_interval <= 0.0 or not np.isfinite(nominal_interval):
        raise ValueError("Could not infer a positive nominal ROI timestamp interval")
    max_gap_s = nominal_interval * max_gap_factor
    run_starts = np.r_[0, np.flatnonzero(intervals > max_gap_s) + 1]
    run_ends = np.r_[run_starts[1:], len(frames)]
    groups: list[FrameSource] = []
    discarded_short_groups: list[dict[str, object]] = []
    for group_index, (start, end) in enumerate(zip(run_starts, run_ends), start=1):
        selected = frames[int(start):int(end)]
        if len(selected) < min_group_frames:
            discarded_short_groups.append({
                "source_group_index": group_index,
                "first_frame_index": selected[0].frame_index,
                "last_frame_index": selected[-1].frame_index,
                "first_timestamp_s": selected[0].timestamp_s,
                "last_timestamp_s": selected[-1].timestamp_s,
                "frame_count": len(selected),
                "invalid_reason": f"Only {len(selected)} images; need at least {min_group_frames}",
            })
            continue
        rate = (len(selected) - 1) / (selected[-1].elapsed_s - selected[0].elapsed_s)
        metadata = dict(source.metadata or {})
        metadata["continuous_group"] = {
            "source_group_index": group_index,
            "first_frame_index": selected[0].frame_index,
            "last_frame_index": selected[-1].frame_index,
            "frame_count": len(selected),
            "nominal_interval_s": nominal_interval,
            "max_gap_s": max_gap_s,
            "max_gap_factor": max_gap_factor,
        }
        groups.append(FrameSource(
            source.kind,
            f"group_{len(groups) + 1:03d}_{selected[0].frame_index:06d}_{selected[-1].frame_index:06d}",
            float(rate), selected, source.metadata_path, metadata, source.calibration_path,
        ))
    LOGGER.info(
        "Timestamp grouping: %d valid groups, %d skipped short-group frames, "
        "nominal dt=%.3f ms, permitted gap=%.3f ms, min group=%d frames",
        len(groups), sum(int(group["frame_count"]) for group in discarded_short_groups), nominal_interval * 1000.0,
        max_gap_s * 1000.0, min_group_frames,
    )
    return groups, discarded_short_groups

def _load_sequence_image(frame: TimedFrame) -> np.ndarray:
    """Decode one stored BGR image and fail with its exact path if needed."""

    assert frame.image_path is not None
    image = cv2.imread(str(frame.image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not decode image: {frame.image_path}")
    return image

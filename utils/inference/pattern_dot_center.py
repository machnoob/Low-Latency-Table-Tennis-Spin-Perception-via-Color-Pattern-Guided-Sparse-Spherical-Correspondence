"""Single-ROI and batched inference interface for the Color-State Dot Detector (CSDD)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import cv2
import numpy as np
import torch

from utils.module.instance_segmentation import (
    QueryPatternDotCenterDetector,
    load_query_pattern_dot_checkpoint,
)


DetectorBackend = Literal["color_center"]

DEFAULT_DETECTOR_SCORE_THRESHOLDS: dict[DetectorBackend, float] = {
    "color_center": 0.5,
}

COLOR_CENTER_CHECKPOINT_DEFAULT_THRESHOLDS = {
    "valid_only": 0.7,
    "original": 0.5,
}


def default_detector_score_threshold(backend: DetectorBackend, checkpoint: str | Path) -> float:
    """Return the default valid-state score threshold for a CSDD checkpoint."""
    run_name = Path(checkpoint).parent.parent.name
    return COLOR_CENTER_CHECKPOINT_DEFAULT_THRESHOLDS.get(
        run_name, DEFAULT_DETECTOR_SCORE_THRESHOLDS[backend],
    )


@dataclass(frozen=True)
class CenterDetections:
    """Point-center detection output with color and observation-state predictions."""

    centers: np.ndarray
    scores: np.ndarray
    backend: DetectorBackend
    colors: np.ndarray | None = None
    color_probs: np.ndarray | None = None
    states: np.ndarray | None = None
    state_probs: np.ndarray | None = None
    query_indices: np.ndarray | None = None

    @property
    def color_aware(self) -> bool:
        return self.colors is not None

    def as_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "color_aware": self.color_aware,
            "centers": self.centers,
            "scores": self.scores,
            "colors": self.colors,
            "color_probs": self.color_probs,
            "states": self.states,
            "state_probs": self.state_probs,
            "query_indices": self.query_indices,
        }


class CenterDetectorAdapter(Protocol):
    backend: DetectorBackend

    def infer(self, image_bgr: np.ndarray, score_threshold: float | None) -> CenterDetections: ...

    def infer_batch(
        self,
        images_bgr: list[np.ndarray],
        score_threshold: float | None,
    ) -> list[CenterDetections]: ...


class ColorCenterAdapter:
    """Inference adapter for QueryPatternDotCenterDetector (CSDD)."""

    backend: DetectorBackend = "color_center"

    def __init__(
        self,
        model: QueryPatternDotCenterDetector,
        device: torch.device,
        default_score_threshold: float = 0.5,
    ) -> None:
        self.model = model
        self.device = device
        self.default_score_threshold = float(default_score_threshold)

    def infer_full(self, image_bgr: np.ndarray, score_threshold: float | None = None) -> CenterDetections:
        """Return full CSDD predictions, preserving both valid and uncertain states."""
        return self.infer_full_batch([image_bgr], score_threshold)[0]

    def infer_full_batch(
        self,
        images_bgr: list[np.ndarray],
        score_threshold: float | None = None,
    ) -> list[CenterDetections]:
        """Batched inference returning valid and uncertain predictions."""
        if not images_bgr:
            return []
        rgb = np.stack([
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
            for image in images_bgr
        ]).astype(np.float32) / 255.0
        tensor = torch.from_numpy(rgb).to(self.device)
        threshold = self.default_score_threshold if score_threshold is None else score_threshold
        with torch.inference_mode():
            output = self.model(tensor)
            predictions = [
                self.model.inference(output, image_index, threshold)
                for image_index in range(len(images_bgr))
            ]
        return [
            CenterDetections(
                centers=np.asarray(prediction.centers, dtype=np.float32),
                scores=np.asarray(prediction.scores, dtype=np.float32),
                backend=self.backend,
                colors=np.asarray(prediction.colors, dtype=np.int64),
                color_probs=np.asarray(prediction.color_probs, dtype=np.float32),
                states=np.asarray(prediction.states),
                state_probs=np.asarray(prediction.state_probs, dtype=np.float32),
                query_indices=np.asarray(prediction.query_indices, dtype=np.int64),
            )
            for prediction in predictions
        ]

    @staticmethod
    def _valid_only(prediction: CenterDetections) -> CenterDetections:
        keep = prediction.states == "valid"
        return CenterDetections(
            centers=prediction.centers[keep],
            scores=prediction.scores[keep],
            backend=prediction.backend,
            colors=prediction.colors[keep],
            color_probs=prediction.color_probs[keep],
            states=prediction.states[keep],
            state_probs=prediction.state_probs[keep],
            query_indices=prediction.query_indices[keep],
        )

    def infer_batch(
        self,
        images_bgr: list[np.ndarray],
        score_threshold: float | None = None,
    ) -> list[CenterDetections]:
        """Return retained valid-state queries for every ROI in the batch."""
        return [
            self._valid_only(prediction)
            for prediction in self.infer_full_batch(images_bgr, score_threshold)
        ]

    def infer(self, image_bgr: np.ndarray, score_threshold: float | None = None) -> CenterDetections:
        """Return retained valid-state queries for a single 60x60 ROI."""
        return self.infer_batch([image_bgr], score_threshold)[0]


def load_pattern_dot_center_detector(
    backend: DetectorBackend,
    checkpoint: str | Path,
    device: torch.device,
) -> ColorCenterAdapter:
    """Load the Color-State Dot Detector (CSDD) checkpoint."""
    if backend != "color_center":
        raise ValueError(f"Unsupported detector backend {backend!r}; expected 'color_center' (CSDD)")
    return ColorCenterAdapter(
        load_query_pattern_dot_checkpoint(checkpoint, device),
        device,
        default_detector_score_threshold(backend, checkpoint),
    )


def draw_center_detections(image_bgr: np.ndarray, detections: CenterDetections, scale: int = 8) -> np.ndarray:
    """Render predicted dot centers, color labels, and state confidences onto an upscaled ROI."""
    canvas = cv2.resize(image_bgr, (60 * scale, 60 * scale), interpolation=cv2.INTER_NEAREST)
    palette = ((20, 20, 20), (203, 105, 255), (0, 220, 255), (80, 200, 50))
    for index, (center, score) in enumerate(zip(detections.centers, detections.scores)):
        point = tuple(int(round(float(value) * scale)) for value in center)
        if detections.colors is None:
            color, label = (255, 255, 0), "dot"
        else:
            color = palette[int(detections.colors[index])]
            state = "valid" if detections.states is None else str(detections.states[index])
            label = state[0]
        cv2.drawMarker(canvas, point, color, cv2.MARKER_CROSS, max(5, scale), 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"{label}:{float(score):.2f}",
            (point[0] + 2, point[1] - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


__all__ = [
    "CenterDetections",
    "ColorCenterAdapter",
    "COLOR_CENTER_CHECKPOINT_DEFAULT_THRESHOLDS",
    "DEFAULT_DETECTOR_SCORE_THRESHOLDS",
    "DetectorBackend",
    "default_detector_score_threshold",
    "draw_center_detections",
    "load_pattern_dot_center_detector",
]

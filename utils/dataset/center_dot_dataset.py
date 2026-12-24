"""Dataset for query-based Pattern Dot center detection."""

from __future__ import annotations

from multiprocessing import Value
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .center_annotation import CENTER_COLOR_NAMES, CENTER_STATES, validate_center_record


def center_dot_collate(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return batch


class CenterDotDataset(Dataset):
    """Load 60x60 RGB ROIs and valid/uncertain center annotations."""

    def __init__(
        self,
        annotations: list[dict[str, Any]],
        annotation_root: str | Path,
        input_size: int = 60,
        color_names: tuple[str, ...] = CENTER_COLOR_NAMES,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        if not annotations or input_size <= 0:
            raise ValueError("Need annotations and a positive input size")
        if tuple(color_names) != CENTER_COLOR_NAMES:
            raise ValueError(f"Center detector color order is fixed to {CENTER_COLOR_NAMES}")
        normalized_annotations = [validate_center_record(record) for record in annotations]
        self.annotations = [
            record for record in normalized_annotations if not record.get("skip_training", False)
        ]
        if not self.annotations:
            raise ValueError("No trainable annotations remain after filtering skipped samples")
        self.annotation_root = Path(annotation_root)
        self.input_size = int(input_size)
        self.color_names = tuple(color_names)
        self.augment = bool(augment)
        self.seed = int(seed)
        self._epoch = Value("q", 0, lock=False)

    def __len__(self) -> int:
        return len(self.annotations)

    def set_epoch(self, epoch: int) -> None:
        self._epoch.value = int(epoch)

    def _path(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.annotation_root / path

    def _augment(
        self,
        image: np.ndarray,
        centers: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Synchronously rotate the ROI/centres, then apply global brightness jitter."""
        angle = float(rng.uniform(-180.0, 180.0))
        rotation_center = ((self.input_size - 1) / 2.0, (self.input_size - 1) / 2.0)
        transform = cv2.getRotationMatrix2D(rotation_center, angle, 1.0)
        image = cv2.warpAffine(
            image,
            transform,
            (self.input_size, self.input_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        if centers.size:
            homogeneous = np.concatenate(
                (centers.astype(np.float64, copy=False), np.ones((len(centers), 1), dtype=np.float64)),
                axis=1,
            )
            centers = homogeneous @ transform.T
        centers = centers.astype(np.float32, copy=False)
        brightness = float(rng.uniform(0.7, 1.3))
        image = np.clip(image.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
        return image, centers

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.annotations[index]
        image_path = self._path(record["image"])
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not load ROI image: {image_path}")
        if image.shape[:2] != (self.input_size, self.input_size):
            image = cv2.resize(image, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        dots = record["dots"]
        centers_array = np.asarray([dot["center_xy"] for dot in dots], dtype=np.float32).reshape(-1, 2)
        if self.augment:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(self._epoch.value), index]))
            image, centers_array = self._augment(image, centers_array, rng)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        centers = torch.from_numpy(np.ascontiguousarray(centers_array))
        colors = torch.tensor([
            self.color_names.index(dot["color"]) if dot["state"] == "valid" else -1
            for dot in dots
        ], dtype=torch.long)
        states = torch.tensor([CENTER_STATES.index(dot["state"]) for dot in dots], dtype=torch.long)
        return {
            "image": torch.from_numpy(image.transpose(2, 0, 1)),
            "centers": centers,
            "location_hints": centers.clone(),
            "colors": colors,
            "states": states,
            "sample_index": record.get("sample_index", index),
            "image_path": str(image_path),
        }


__all__ = ["CenterDotDataset", "center_dot_collate"]

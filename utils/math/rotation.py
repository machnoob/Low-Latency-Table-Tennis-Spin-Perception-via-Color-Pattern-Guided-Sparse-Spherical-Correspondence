"""SO(3) utilities."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def rotation_error_deg(estimated: np.ndarray, reference: np.ndarray) -> float:
    rel = np.asarray(estimated, dtype=np.float64) @ np.asarray(reference, dtype=np.float64).T
    return float(np.degrees(np.arccos(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))))


def rotation_matrix_to_euler_deg(matrix: np.ndarray, sequence: str = "zyx") -> np.ndarray:
    return Rotation.from_matrix(np.asarray(matrix, dtype=np.float64)).as_euler(sequence, degrees=True)


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    return Rotation.random(random_state=rng).as_matrix()

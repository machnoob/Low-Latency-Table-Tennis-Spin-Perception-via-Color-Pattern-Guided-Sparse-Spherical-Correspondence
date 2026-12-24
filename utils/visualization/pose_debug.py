"""3-D pose alignment visualization."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_pose_figure(observations: np.ndarray, template_points: np.ndarray, rotation: np.ndarray, transport: np.ndarray, path: str | Path) -> None:
    """Save a 3-D view of observations, rotated template points, and strong transport links."""
    rotated = np.asarray(template_points) @ np.asarray(rotation).T
    observations = np.asarray(observations)
    fig = plt.figure(figsize=(7, 6)); ax = fig.add_subplot(111, projection="3d")
    ax.scatter(*observations.T, c="tab:blue", s=45, label="observed")
    ax.scatter(*rotated.T, c="tab:orange", s=20, alpha=0.6, label="R template")
    for a, i in zip(*np.nonzero(transport > max(transport.max(initial=0) * 0.25, 1e-5))):
        ax.plot([observations[a, 0], rotated[i, 0]], [observations[a, 1], rotated[i, 1]], [observations[a, 2], rotated[i, 2]], color="gray", alpha=min(1.0, float(transport[a, i] * 20)))
    ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1), xlabel="x", ylabel="y", zlabel="z")
    ax.legend(); ax.set_title("Single weighted-Wahba pose"); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)

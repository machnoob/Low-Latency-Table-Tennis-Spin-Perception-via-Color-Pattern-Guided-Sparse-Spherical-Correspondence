"""Matplotlib correspondence and matrix diagnostics without seaborn."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np


def save_matrix_figure(
    matrix: np.ndarray,
    path: str | Path,
    title: str,
    xlabels: Sequence[str] | None = None,
    ylabels: Sequence[str] | None = None,
) -> None:
    """Save a labeled matrix image for a matching cost or transport array."""
    matrix = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(max(6, matrix.shape[1] * 0.35), max(3, matrix.shape[0] * 0.4)))
    image = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap="viridis")
    ax.set_title(title); ax.set_xlabel("template"); ax.set_ylabel("observation")
    if xlabels is not None:
        ax.set_xticks(np.arange(len(xlabels)), xlabels, rotation=90, fontsize=7)
    if ylabels is not None:
        ax.set_yticks(np.arange(len(ylabels)), ylabels, fontsize=8)
    fig.colorbar(image, ax=ax); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def save_matching_figure(
    observation_points: np.ndarray,
    template_points: np.ndarray,
    hard_correspondences: list[dict[str, object]],
    template_color_names: np.ndarray,
    path: str | Path,
) -> None:
    """Save a 2-D observation/template correspondence visualization."""
    obs, template = np.asarray(observation_points), np.asarray(template_points)
    fig, ax = plt.subplots(figsize=(10, 5))
    left = obs[:, :2]
    right = template[:, :2] + np.array([3.0, 0.0])
    ax.scatter(left[:, 0], left[:, 1], c="tab:blue", label="observed")
    ax.scatter(right[:, 0], right[:, 1], c="tab:orange", label="template")
    for i, xy in enumerate(left): ax.text(xy[0], xy[1], f" o{i}", fontsize=8)
    for i, xy in enumerate(right): ax.text(xy[0], xy[1], f" t{i}:{template_color_names[i]}", fontsize=6)
    for match in hard_correspondences:
        a, i = int(match["observation_index"]), match["template_index"]
        if i is None:
            ax.scatter(*left[a], marker="x", s=80, c="red")
        else:
            ax.plot([left[a, 0], right[int(i), 0]], [left[a, 1], right[int(i), 1]], "k-", alpha=0.5)
    ax.set_aspect("equal"); ax.legend(); ax.set_title("Hard correspondences (display only)"); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)

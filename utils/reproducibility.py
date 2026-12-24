"""Small reproducibility helpers shared by training and inference entrypoints."""

from __future__ import annotations


def set_reproducible_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch without making configuration global."""
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


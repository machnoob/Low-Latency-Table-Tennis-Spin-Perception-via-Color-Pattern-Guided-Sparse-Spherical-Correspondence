"""Small numerical kernels for already validated finite arrays."""

from __future__ import annotations

import numpy as np


def stable_logsumexp(
    values: np.ndarray,
    axis: int,
    keepdims: bool = False,
) -> np.ndarray:
    """NumPy log-sum-exp without SciPy's repeated input-validation overhead."""
    maximum = np.max(values, axis=axis, keepdims=True)
    result = maximum + np.log(
        np.sum(np.exp(values - maximum), axis=axis, keepdims=True)
    )
    return result if keepdims else np.squeeze(result, axis=axis)

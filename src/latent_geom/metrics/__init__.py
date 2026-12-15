"""Metric aggregation: one trajectory -> one flat feature dictionary."""
from __future__ import annotations

import numpy as np

from .geometry import (
    PREPROCESS_MODES,
    anisotropy_metrics,
    cosine_metrics,
    dispersion_metrics,
    path_metrics,
    preprocess,
    recurrence_metrics,
)
from .spectral import intrinsic_metrics, spectral_metrics


def trajectory_metrics(
    X: np.ndarray,
    modes: tuple[str, ...] = PREPROCESS_MODES,
    k_local: int = 10,
) -> dict[str, float]:
    """Compute the full metric family for every preprocessing variant.

    Parameters
    ----------
    X : (T, d) trajectory in the original representation space.
    modes : preprocessing variants; see geometry.preprocess.

    Returns
    -------
    Flat dictionary with keys "<mode>.<metric>".
    """
    X = np.asarray(X, dtype=np.float64)
    out: dict[str, float] = {}
    for mode in modes:
        Y = preprocess(X, mode)
        block: dict[str, float] = {}
        block.update(path_metrics(Y))
        block.update(cosine_metrics(Y))
        block.update(recurrence_metrics(Y))
        block.update(dispersion_metrics(Y))
        block.update(spectral_metrics(Y))
        block.update(intrinsic_metrics(Y, k=k_local))
        if mode == "raw":
            block.update(anisotropy_metrics(Y))
        for k, v in block.items():
            out[f"{mode}.{k}"] = float(v)
    return out

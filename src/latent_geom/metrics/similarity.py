"""Representational similarity across layers and across models."""
from __future__ import annotations

import numpy as np


def _center(X: np.ndarray) -> np.ndarray:
    return np.asarray(X, dtype=np.float64) - np.mean(X, axis=0, keepdims=True)


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA (Kornblith et al. 2019); requires equal sample counts."""
    X = _center(X)
    Y = _center(Y)
    if X.shape[0] != Y.shape[0] or X.shape[0] < 2:
        return float("nan")
    num = np.linalg.norm(Y.T @ X, "fro") ** 2
    den = np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")
    return float(num / max(den, 1e-12))


def rbf_cka(X: np.ndarray, Y: np.ndarray, sigma_frac: float = 0.5) -> float:
    def K(A):
        A = _center(A)
        D = np.sum((A[:, None, :] - A[None, :, :]) ** 2, axis=-1)
        med = np.median(D[D > 0]) if np.any(D > 0) else 1.0
        return np.exp(-D / max(2 * sigma_frac * sigma_frac * med, 1e-12))

    Kx, Ky = K(X), K(Y)
    hsic = np.sum((Kx - Kx.mean()) * (Ky - Ky.mean()))
    vx = np.sqrt(np.sum((Kx - Kx.mean()) ** 2))
    vy = np.sqrt(np.sum((Ky - Ky.mean()) ** 2))
    return float(hsic / max(vx * vy, 1e-12))


def procrustes_residual(X: np.ndarray, Y: np.ndarray) -> float:
    """Normalized residual after the best orthogonal alignment (equal shape)."""
    X = _center(X)
    Y = _center(Y)
    if X.shape != Y.shape:
        return float("nan")
    U, _, Vt = np.linalg.svd(X.T @ Y)
    R = U @ Vt
    Xa = X @ R
    num = np.linalg.norm(Xa - Y)
    den = np.linalg.norm(Y) + 1e-12
    return float(num / den)


def subspace_overlap(X: np.ndarray, Y: np.ndarray, k: int = 5) -> float:
    """Mean squared cosine of the top-k principal subspaces."""
    def basis(A):
        A = _center(A)
        U, _, _ = np.linalg.svd(A, full_matrices=False)
        return U[:, : min(k, U.shape[1])]

    Bx, By = basis(X), basis(Y)
    M = Bx.T @ By
    return float(np.mean(np.linalg.svd(M, compute_uv=False) ** 2))


def layer_similarity_profile(layer_states: np.ndarray) -> dict[str, list[float]]:
    """Adjacent-layer CKA, cosine, Procrustes residual for (L+1, T, d) states."""
    L = layer_states.shape[0]
    cka, cos, proc = [], [], []
    for i in range(L - 1):
        A, B = layer_states[i], layer_states[i + 1]
        cka.append(linear_cka(A, B))
        An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
        Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
        cos.append(float(np.mean(np.sum(An * Bn, axis=1))))
        proc.append(procrustes_residual(A, B))
    return {"adjacent_cka": cka, "adjacent_cosine": cos, "adjacent_procrustes": proc}


def relative_depth_profile(values: list[float], n_layers: int, grid: np.ndarray) -> np.ndarray:
    """Interpolate a per-layer profile onto a common relative-depth grid.

    Layer l (0..L) is placed at depth l / L, so embedding depth is 0 and the
    final residual stream is 1.
    """
    vals = np.asarray(values, dtype=np.float64)
    depths = np.arange(len(vals)) / max(n_layers, 1)
    return np.interp(grid, depths, vals)

"""Projection utilities for latent-state visualization.

PCA is the primary, interpretable projection and is always fitted on a
shared basis when comparing conditions within one representation space.
UMAP is secondary and exploratory. Every projection reports explained
variance; metrics are never computed in the projected space.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Projection:
    kind: str
    components: np.ndarray  # (n_components, d)
    mean: np.ndarray
    explained_variance_ratio: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=np.float64) - self.mean) @ self.components.T


def fit_pca(states: list[np.ndarray] | np.ndarray, n_components: int = 3) -> Projection:
    """Fit PCA on the concatenation of all states (shared basis)."""
    X = np.concatenate(states, axis=0) if isinstance(states, list) else np.asarray(states)
    X = X.astype(np.float64)
    mean = X.mean(axis=0, keepdims=True)
    Xc = X - mean
    # economy SVD on the smaller side
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(n_components, Vt.shape[0])
    var = (S**2) / max(X.shape[0] - 1, 1)
    ratio = var[:k] / max(var.sum(), 1e-12)
    return Projection("pca", Vt[:k], mean[0], ratio)


def fit_umap(states: list[np.ndarray] | np.ndarray, n_components: int = 2, n_neighbors: int = 15, min_dist: float = 0.1, seed: int = 0):
    """UMAP on the concatenation of states; returns (embedding, reducer)."""
    try:
        import umap
    except Exception:
        from sklearn.manifold import TSNE

        X = np.concatenate(states, axis=0) if isinstance(states, list) else np.asarray(states)
        return TSNE(n_components=n_components, random_state=seed, perplexity=min(30, len(X) - 1)).fit_transform(X), None
    X = np.concatenate(states, axis=0) if isinstance(states, list) else np.asarray(states)
    reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist, random_state=seed)
    return reducer.fit_transform(X), reducer


def project_by_domain(domain_states: dict[str, np.ndarray], n_components: int = 2) -> tuple[dict[str, np.ndarray], Projection]:
    """Shared PCA basis across domains; returns per-domain projections."""
    ordered = [domain_states[k] for k in sorted(domain_states)]
    proj = fit_pca(ordered, n_components)
    return {k: proj.transform(v) for k, v in domain_states.items()}, proj

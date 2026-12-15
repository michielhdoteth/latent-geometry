"""Spectral metrics, effective rank and intrinsic dimensionality.

All spectra are the eigenvalues of the sample covariance of X (T x d).
Because T is typically far below d, we compute the T x T Gram matrix and
use its eigenvalues, which equal the non-zero covariance eigenvalues
(up to the 1/(T-1) factor, which cancels in every normalized quantity).

Definitions (documented in docs/methods.md):
  spectral_entropy      H = -sum_i p_i ln p_i,  p_i = lambda_i / sum lambda
  spectral_entropy_norm H / ln(r), r = number of eigenvalues > tol
  effective_rank        exp(H)                       (Roy & Vetterli 2007)
  participation_ratio   (sum lambda)^2 / sum lambda^2
  stable_rank           sum lambda / max lambda
  top1_share            lambda_1 / sum lambda
  two_nn                TwoNN estimator (Facco et al. 2017)
  mle_dim               Levina-Bickel MLE with k neighbours
  pca90 / pca95         components for 90% / 95% cumulative variance
  local_dim_k           mean local PCA dimension (90%) over kNN neighbourhoods
"""
from __future__ import annotations

import numpy as np

from .geometry import pairwise_distances

EPS = 1e-12
TOL = 1e-10


def covariance_eigenvalues(X: np.ndarray, center: bool = True) -> np.ndarray:
    Y = np.asarray(X, dtype=np.float64)
    if center:
        Y = Y - Y.mean(axis=0, keepdims=True)
    T = Y.shape[0]
    if T < 2:
        return np.zeros(0)
    G = (Y @ Y.T) / (T - 1)
    lam = np.linalg.eigvalsh(G)[::-1]
    return np.clip(lam, 0.0, None)


def spectral_metrics(X: np.ndarray) -> dict[str, float]:
    lam = covariance_eigenvalues(X, center=True)
    if lam.size == 0 or lam.sum() <= TOL:
        keys = ["spectral_entropy", "spectral_entropy_norm", "effective_rank", "participation_ratio", "stable_rank", "top1_share"]
        return {k: float("nan") for k in keys}
    p = lam / lam.sum()
    nz = p[p > TOL]
    H = float(-np.sum(nz * np.log(nz)))
    r = int(np.sum(lam > TOL * lam[0]))
    return {
        "spectral_entropy": H,
        "spectral_entropy_norm": H / max(np.log(max(r, 2)), EPS),
        "effective_rank": float(np.exp(H)),
        "participation_ratio": float(lam.sum() ** 2 / max(np.sum(lam * lam), EPS)),
        "stable_rank": float(lam.sum() / max(lam[0], EPS)),
        "top1_share": float(lam[0] / lam.sum()),
    }


def two_nn(X: np.ndarray, trim: float = 1.0) -> float:
    """TwoNN intrinsic dimension.

    Under the TwoNN model (Facco et al. 2017) mu = r2/r1 satisfies
    P(mu > m) = m^-d, so log(mu) is exponential with rate d and the MLE is
    d = 1 / mean(log mu). This is used instead of the original EDF slope fit,
    which is strongly biased upward at finite sample size (validated on
    Gaussian clouds of known dimension in tests/test_metrics.py).
    `trim` < 1 discards the largest mu values.
    """
    T = X.shape[0]
    if T < 4:
        return float("nan")
    D = pairwise_distances(X)
    np.fill_diagonal(D, np.inf)
    sorted_d = np.sort(D, axis=1)
    r1, r2 = sorted_d[:, 0], sorted_d[:, 1]
    ok = (r1 > EPS) & (r2 > r1)
    mu = r2[ok] / r1[ok]
    if mu.size < 4:
        return float("nan")
    if trim < 1.0:
        mu = np.sort(mu)[: max(4, int(trim * mu.size))]
    mean_log = float(np.mean(np.log(mu)))
    if mean_log <= EPS:
        return float("nan")
    return 1.0 / mean_log


def mle_dim(X: np.ndarray, k: int = 10) -> float:
    """Levina-Bickel maximum-likelihood intrinsic dimension."""
    T = X.shape[0]
    k = min(k, T - 1)
    if k < 2:
        return float("nan")
    D = pairwise_distances(X)
    np.fill_diagonal(D, np.inf)
    sorted_d = np.sort(D, axis=1)[:, :k]
    Tk = sorted_d[:, -1:]
    ratios = sorted_d[:, :-1]
    ok = (ratios > EPS) & (Tk > EPS)
    with np.errstate(divide="ignore"):
        logs = np.where(ok, np.log(Tk / np.maximum(ratios, EPS)), 0.0)
    denom = np.mean(logs, axis=1)
    valid = denom > EPS
    if not np.any(valid):
        return float("nan")
    return float(np.mean(1.0 / denom[valid]))


def pca_dimension(X: np.ndarray, variance: float = 0.9) -> int:
    lam = covariance_eigenvalues(X, center=True)
    if lam.size == 0 or lam.sum() <= TOL:
        return 0
    cum = np.cumsum(lam) / lam.sum()
    return int(np.searchsorted(cum, variance) + 1)


def local_dim(X: np.ndarray, k: int = 10, variance: float = 0.9) -> float:
    """Mean local PCA dimension over kNN neighbourhoods."""
    T = X.shape[0]
    k = min(k, T - 1)
    if k < 3:
        return float("nan")
    D = pairwise_distances(X)
    dims = []
    for t in range(T):
        idx = np.argsort(D[t])[1 : k + 1]
        dims.append(pca_dimension(X[idx], variance))
    return float(np.mean(dims))


def intrinsic_metrics(X: np.ndarray, k: int = 10) -> dict[str, float]:
    return {
        "two_nn": two_nn(X),
        "mle_dim": mle_dim(X, k=k),
        "pca90": float(pca_dimension(X, 0.90)),
        "pca95": float(pca_dimension(X, 0.95)),
        "local_dim_k": local_dim(X, k=k),
    }

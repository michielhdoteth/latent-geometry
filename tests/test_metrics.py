"""Analytic validation of the geometric metric suite on synthetic trajectories.

Every metric is checked against a construction with a known answer:
  straight line   curvature 0, tortuosity 1, effective rank 1
  circle          curvature 1/r, angular path ~2*pi
  Gaussian cloud  intrinsic dimension ~ d
  periodic path   high recurrence, high temporal coherence
  duplicates      zero path length, maximal recurrence
"""
import numpy as np
import pytest

from latent_geom.metrics import trajectory_metrics
from latent_geom.metrics.geometry import (
    anisotropy_metrics,
    cosine_metrics,
    pairwise_distances,
    path_metrics,
    preprocess,
    recurrence_metrics,
)
from latent_geom.metrics.similarity import (
    linear_cka,
    procrustes_residual,
    relative_depth_profile,
    subspace_overlap,
)
from latent_geom.metrics.spectral import (
    covariance_eigenvalues,
    mle_dim,
    pca_dimension,
    spectral_metrics,
    two_nn,
)


def line(T=20, d=8, step=0.5):
    direction = np.zeros(d)
    direction[0] = 1.0
    return np.arange(T)[:, None] * step * direction[None, :]


def circle(T=360, r=2.0):
    t = np.linspace(0, 2 * np.pi, T, endpoint=False)
    return np.stack([r * np.cos(t), r * np.sin(t)], axis=1)


def gaussian(T=500, d=10, seed=0):
    return np.random.default_rng(seed).normal(size=(T, d))


# ------------------------------------------------------------------- basics
def test_preprocess_variants():
    X = gaussian(50, 6)
    assert np.allclose(preprocess(X, "raw"), X)
    assert np.allclose(preprocess(X, "centered").mean(axis=0), 0, atol=1e-10)
    scaled = preprocess(X, "scaled")
    assert np.isclose(np.sqrt(np.mean(scaled**2)), 1.0)
    l2 = preprocess(X, "l2")
    assert np.allclose(np.linalg.norm(l2, axis=1), 1.0)


def test_pairwise_distances_matches_loop():
    X = gaussian(12, 5)
    D = pairwise_distances(X)
    ref = np.array([[np.linalg.norm(X[i] - X[j]) for j in range(12)] for i in range(12)])
    assert np.allclose(D, ref, atol=1e-6)
    assert np.allclose(D, D.T)


# --------------------------------------------------------------------- path
def test_straight_line_geometry():
    m = path_metrics(line(T=20, d=8, step=0.5))
    assert np.isclose(m["path_length"], 19 * 0.5)
    assert np.isclose(m["end_to_end"], 19 * 0.5)
    assert np.isclose(m["tortuosity"], 1.0)
    assert np.isclose(m["path_efficiency"], 1.0)
    assert np.isclose(m["angular_path_length"], 0.0)
    assert np.isclose(m["curvature_mean"], 0.0)


def test_circle_curvature():
    r = 2.0
    X = circle(T=720, r=r)
    m = path_metrics(X)
    assert np.isclose(m["curvature_mean"], 1 / r, rtol=0.02)
    assert np.isclose(m["angular_path_length"], 2 * np.pi * (719 / 720), rtol=0.01)
    assert m["tortuosity"] > 50  # nearly closed


def test_path_length_is_additive_under_subdivision():
    X = gaussian(10, 4)
    mid = 0.5 * (X[:-1] + X[1:])
    X2 = np.empty((2 * len(X) - 1, 4))
    X2[0::2] = X
    X2[1::2] = mid
    assert np.isclose(path_metrics(X)["path_length"], path_metrics(X2)["path_length"])


# ------------------------------------------------------------------- cosine
def test_cosine_self_similarity():
    X = np.tile(np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]), (1, 1))
    m = cosine_metrics(X)
    assert np.isclose(m["cos_self_global"], 1.0)
    assert np.isclose(m["cos_self_lag1"], 1.0)
    Y = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    assert np.isclose(cosine_metrics(Y)["cos_self_global"], -1 / 3)


# --------------------------------------------------------------- recurrence
def test_periodic_recurrence():
    t = np.arange(100)
    X = np.stack([np.cos(2 * np.pi * t / 10), np.sin(2 * np.pi * t / 10)], axis=1)
    m = recurrence_metrics(X, k=3, temporal_window=1)
    assert m["recurrence_rate"] > 0.05
    assert m["determinism"] > 0.9
    # nearest neighbours of a fast periodic signal are one period away
    assert m["knn_temporal_coherence"] < 0.5

    walk = np.stack([np.arange(100), np.sin(np.arange(100) / 5)], axis=1)
    assert recurrence_metrics(walk, k=3, temporal_window=2)["knn_temporal_coherence"] > 0.8


def test_duplicate_points():
    X = np.ones((10, 3))
    m = recurrence_metrics(X)
    assert m["recurrence_rate"] > 0.89  # max off-diagonal rate is 1 - 1/T
    assert path_metrics(X)["path_length"] == 0.0


# ----------------------------------------------------------------- spectral
def test_line_spectrum():
    s = spectral_metrics(line(T=30, d=8))
    assert s["effective_rank"] < 1.05
    assert s["top1_share"] > 0.999
    assert s["spectral_entropy"] < 0.01


def test_gaussian_spectrum():
    X = gaussian(T=400, d=10)
    s = spectral_metrics(X)
    assert 8 < s["effective_rank"] < 11
    assert s["spectral_entropy_norm"] > 0.8
    lam = covariance_eigenvalues(X)
    assert len(lam) == 400  # T eigenvalues returned
    assert np.sum(lam > 1e-10) == 10  # rank is min(T-1, d) = d = 10


def test_two_nn_recovers_dimension():
    for d in (2, 5, 10):
        est = two_nn(gaussian(T=800, d=d, seed=d))
        assert abs(est - d) < 1.5, (d, est)


def test_mle_and_pca_dimension():
    X = gaussian(T=500, d=10)
    assert abs(mle_dim(X) - 10) < 2.0
    assert pca_dimension(X, 0.9) <= 10
    assert mle_dim(line(T=50, d=5)) < 1.5


# --------------------------------------------------------------- anisotropy
def test_anisotropy_detects_common_direction():
    rng = np.random.default_rng(0)
    isotropic = rng.normal(size=(200, 8))
    shifted = isotropic + np.array([10.0] + [0.0] * 7)
    a0 = anisotropy_metrics(isotropic)
    a1 = anisotropy_metrics(shifted)
    assert a1["anisotropy_mean_norm"] > a0["anisotropy_mean_norm"]
    assert a1["anisotropy_pair_cos"] > a0["anisotropy_pair_cos"]


# ------------------------------------------------------------------- CKA
def test_cka_properties():
    X = gaussian(80, 6, seed=1)
    assert np.isclose(linear_cka(X, X), 1.0)
    Y = X * 3.0 + 7.0
    assert np.isclose(linear_cka(X, Y), 1.0, atol=1e-6)  # isotropic scaling
    perm = np.random.default_rng(2).permutation(80)
    Z = np.random.default_rng(3).normal(size=(80, 6))
    assert np.isclose(linear_cka(X[perm], Z[perm]), linear_cka(X, Z), atol=1e-10)  # joint permutation
    assert linear_cka(X, Z) < 0.5


def test_procrustes_rotation_invariance():
    X = gaussian(60, 6, seed=4)
    Q, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(6, 6)))
    assert procrustes_residual(X, X @ Q) < 1e-8
    assert procrustes_residual(X, gaussian(60, 6, seed=6)) > 0.5


def test_subspace_overlap():
    X = gaussian(100, 8, seed=7)
    assert np.isclose(subspace_overlap(X, X, k=4), 1.0)
    Y = gaussian(100, 8, seed=8)
    assert subspace_overlap(X, Y, k=4) < 0.6


def test_relative_depth_profile():
    grid = np.linspace(0, 1, 11)
    vals = [0.0, 1.0, 2.0]  # 3 layers -> depths 0, 0.5, 1
    prof = relative_depth_profile(vals, n_layers=2, grid=grid)
    assert np.isclose(prof[0], 0.0)
    assert np.isclose(prof[5], 1.0)
    assert np.isclose(prof[-1], 2.0)


# --------------------------------------------------------------- aggregate
def test_trajectory_metrics_complete_and_finite():
    rng = np.random.default_rng(0)
    X = np.cumsum(rng.normal(size=(64, 32)), axis=0)
    m = trajectory_metrics(X)
    assert len(m) > 100
    for mode in ("raw", "centered", "scaled", "l2"):
        assert f"{mode}.path_length" in m
        assert f"{mode}.effective_rank" in m
        assert f"{mode}.two_nn" in m
    finite = [v for v in m.values() if np.isfinite(v)]
    assert len(finite) > 0.95 * len(m)
    assert all(v >= 0 for k, v in m.items() if k.endswith(("path_length", "effective_rank", "participation_ratio")))

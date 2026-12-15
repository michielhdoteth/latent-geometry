"""Geometric metrics on a single trajectory X in R^{T x d}.

A trajectory is an ordered sequence of states: token positions within one
layer (type A), layers for one token (type B), or generated positions
(type C). All metrics are computed in the original representation space,
in float64, never in a 2D/3D projection.

Preprocessing variants
  raw       X
  centered  X - mean_t(X)          (trajectory centroid removed)
  scaled    centered / RMS(centered)
  l2        X / ||x_t||            (per-state unit norm)

Metric keys are namespaced "<mode>.<metric>".
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12
PREPROCESS_MODES = ("raw", "centered", "scaled", "l2")


def pairwise_distances(X: np.ndarray) -> np.ndarray:
    sq = np.sum(X * X, axis=1, keepdims=True)
    d2 = sq + sq.T - 2.0 * (X @ X.T)
    return np.sqrt(np.clip(d2, 0.0, None))


def cosine_matrix(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.maximum(norms, EPS)
    return np.clip(Xn @ Xn.T, -1.0, 1.0)


def preprocess(X: np.ndarray, mode: str) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if mode == "raw":
        return X
    if mode == "centered":
        return X - X.mean(axis=0, keepdims=True)
    if mode == "scaled":
        Y = X - X.mean(axis=0, keepdims=True)
        rms = np.sqrt(np.mean(Y * Y))
        return Y / max(rms, EPS)
    if mode == "l2":
        n = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.maximum(n, EPS)
    raise ValueError(f"unknown preprocessing mode {mode!r}")


# --------------------------------------------------------------------- path
def path_metrics(X: np.ndarray) -> dict[str, float]:
    T = X.shape[0]
    out: dict[str, float] = {"n_points": float(T), "dim": float(X.shape[1])}
    if T < 2:
        return out
    D = np.diff(X, axis=0)  # (T-1, d)
    steps = np.linalg.norm(D, axis=1)
    path = float(steps.sum())
    e2e = float(np.linalg.norm(X[-1] - X[0]))
    out.update(
        path_length=path,
        end_to_end=e2e,
        mean_step=float(steps.mean()),
        std_step=float(steps.std()),
        max_step=float(steps.max()),
        path_efficiency=float(e2e / max(path, EPS)),
        tortuosity=float(path / e2e) if e2e > 1e-9 * max(path, EPS) else float("nan"),
    )
    if len(D) >= 2:
        seg = np.linalg.norm(D, axis=1)
        cos = np.sum(D[1:] * D[:-1], axis=1) / np.maximum(seg[1:] * seg[:-1], EPS)
        angles = np.arccos(np.clip(cos, -1.0, 1.0))
        mean_len = 0.5 * (seg[1:] + seg[:-1])
        curv = angles / np.maximum(mean_len, EPS)
        out.update(
            angular_path_length=float(angles.sum()),
            mean_turn_angle=float(angles.mean()),
            max_turn_angle=float(angles.max()),
            curvature_mean=float(curv.mean()),
            curvature_total=float(angles.sum() / max(path, EPS)),
        )
    else:
        out.update(
            angular_path_length=0.0,
            mean_turn_angle=0.0,
            max_turn_angle=0.0,
            curvature_mean=0.0,
            curvature_total=0.0,
        )
    return out


# ------------------------------------------------------------------- cosine
def cosine_metrics(X: np.ndarray) -> dict[str, float]:
    T = X.shape[0]
    out: dict[str, float] = {}
    if T < 2:
        return {"cos_self_global": float("nan"), "cos_self_lag1": float("nan"), "cos_self_lag5": float("nan")}
    C = cosine_matrix(X)
    iu = np.triu_indices(T, k=1)
    out["cos_self_global"] = float(C[iu].mean())
    out["cos_self_lag1"] = float(np.mean(np.diag(C, k=1)))
    out["cos_self_lag5"] = float(np.mean(np.diag(C, k=5))) if T > 5 else float("nan")
    return out


# ---------------------------------------------------------------- recurrence
def recurrence_metrics(X: np.ndarray, k: int = 5, temporal_window: int = 2) -> dict[str, float]:
    T = X.shape[0]
    if T < 4:
        return {"recurrence_rate": float("nan"), "determinism": float("nan"), "knn_temporal_coherence": float("nan")}
    D = pairwise_distances(X)
    off = D[~np.eye(T, dtype=bool)]
    eps = max(0.1 * float(off.mean()), 1e-12 * (1.0 + float(off.max())))
    R = D <= eps
    np.fill_diagonal(R, False)
    rate = float(R.mean())
    det_vals = []
    for i in range(T - 1):
        for j in range(i + 1, T - 1):
            if R[i, j]:
                det_vals.append(1.0 if R[i + 1, j + 1] else 0.0)
    determinism = float(np.mean(det_vals)) if det_vals else float("nan")
    kk = min(k, T - 1)
    coherence = []
    for t in range(T):
        idx = np.argsort(D[t])[1 : kk + 1]
        coherence.append(np.mean(np.abs(idx - t) <= temporal_window))
    return {
        "recurrence_rate": rate,
        "determinism": determinism,
        "knn_temporal_coherence": float(np.mean(coherence)),
        "recurrence_eps": eps,
    }


# ---------------------------------------------------------------- dispersion
def dispersion_metrics(X: np.ndarray) -> dict[str, float]:
    T = X.shape[0]
    if T < 2:
        return {"radius_gyration": 0.0, "dispersion": 0.0, "trace_cov": 0.0}
    mu = X.mean(axis=0, keepdims=True)
    Y = X - mu
    rg = float(np.sqrt(np.mean(np.sum(Y * Y, axis=1))))
    trace_cov = float(np.sum(Y * Y) / max(T - 1, 1))
    return {
        "radius_gyration": rg,
        "dispersion": 2.0 * trace_cov,
        "trace_cov": trace_cov,
    }


# --------------------------------------------------------------- anisotropy
def anisotropy_metrics(X: np.ndarray) -> dict[str, float]:
    """Mean-direction dominance and average pairwise cosine (Ethayarajh-style)."""
    T = X.shape[0]
    rms = float(np.sqrt(np.mean(np.sum(X * X, axis=1))))
    mean_norm = float(np.linalg.norm(X.mean(axis=0)))
    out = {
        "anisotropy_mean_norm": mean_norm / max(rms, EPS),
    }
    if T >= 2:
        C = cosine_matrix(X)
        iu = np.triu_indices(T, k=1)
        out["anisotropy_pair_cos"] = float(C[iu].mean())
    else:
        out["anisotropy_pair_cos"] = float("nan")
    return out


def pooled_anisotropy(trajectories: list[np.ndarray]) -> dict[str, float]:
    """Anisotropy over the pooled states of many trajectories (same layer/model)."""
    if not trajectories:
        return {}
    P = np.concatenate([t for t in trajectories if len(t)], axis=0).astype(np.float64)
    out = anisotropy_metrics(P)
    C = cosine_matrix(P)
    iu = np.triu_indices(len(P), k=1)
    out["pooled_pair_cos"] = float(C[iu].mean()) if len(P) > 1 else float("nan")
    return out

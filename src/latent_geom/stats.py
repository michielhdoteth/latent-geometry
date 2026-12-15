"""Statistical inference utilities for sample-level geometry summaries.

All inference is performed on one value per sample (or per source family),
never on individual token positions, which are strongly correlated within a
sample. Tests are permutation-based and effect sizes are reported alongside
p-values; p-values are corrected with Benjamini-Hochberg where families of
tests are evaluated together.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def bootstrap_ci(
    values: np.ndarray,
    stat=np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI. Returns (estimate, low, high)."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    boot = stat(values[idx], axis=1)
    return float(stat(values)), float(np.quantile(boot, alpha / 2)), float(np.quantile(boot, 1 - alpha / 2))


def permutation_test(
    a: np.ndarray,
    b: np.ndarray,
    stat=np.mean,
    n_perm: int = 5000,
    seed: int = 0,
    two_sided: bool = True,
) -> dict:
    """Difference of statistics between two independent groups."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return {"stat": float("nan"), "p_value": float("nan"), "effect": float("nan"), "n_a": a.size, "n_b": b.size}
    observed = float(stat(a) - stat(b))
    pooled = np.concatenate([a, b])
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        diff = float(stat(pooled[: a.size]) - stat(pooled[a.size :]))
        if two_sided:
            count += abs(diff) >= abs(observed) - 1e-15
        else:
            count += diff >= observed - 1e-15
    p = (count + 1) / (n_perm + 1)
    return {
        "stat": observed,
        "p_value": float(p),
        "effect": cliffs_delta(a, b),
        "effect_cohen_d": cohen_d(a, b),
        "n_a": int(a.size),
        "n_b": int(b.size),
    }


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Non-parametric effect size in [-1, 1]."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size == 0 or b.size == 0:
        return float("nan")
    gt = sum(np.sum(ai > b) for ai in a)
    lt = sum(np.sum(ai < b) for ai in a)
    return float((gt - lt) / (a.size * b.size))


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 2 or b.size < 2:
        return float("nan")
    pooled = np.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else float("nan")


def bh_correction(pvalues: list[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), preserving order."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    n = pv.size
    if n == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * n / (np.arange(1, n + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    tmp = np.empty(n)
    tmp[order] = q
    out[ok] = tmp
    return out


def permutation_importance_test(
    features: np.ndarray,
    labels: np.ndarray,
    score_fn,
    n_perm: int = 200,
    seed: int = 0,
) -> dict:
    """Test whether labels are predictable from features beyond chance.

    score_fn(features, labels) -> held-out score. Labels are permuted and the
    whole cross-validation is repeated for each permutation.
    """
    features = np.asarray(features, dtype=float)
    labels = np.asarray(labels)
    observed = float(score_fn(features, labels))
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        null[i] = score_fn(features, rng.permutation(labels))
    p = (1 + np.sum(null >= observed)) / (n_perm + 1)
    return {
        "score": observed,
        "null_mean": float(null.mean()),
        "null_p95": float(np.quantile(null, 0.95)),
        "p_value": float(p),
        "effect": float(observed - null.mean()),
    }

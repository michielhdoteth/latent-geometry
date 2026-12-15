"""Shared helpers for experiments: loading metric tables, feature sets, CV."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import RAW_DIR, load_json
from ..data.domains import ALL_DOMAINS, TEXT_DOMAINS, build_corpus


#: Primary metric set, chosen a priori to cover shape (centered/scaled),
#: scale (raw), and directional (l2) geometry without including near-duplicates.
PRIMARY = [
    ("centered", "path_length"),
    ("centered", "mean_step"),
    ("centered", "angular_path_length"),
    ("centered", "mean_turn_angle"),
    ("centered", "curvature_mean"),
    ("centered", "tortuosity"),
    ("centered", "path_efficiency"),
    ("centered", "cos_self_global"),
    ("centered", "recurrence_rate"),
    ("centered", "determinism"),
    ("centered", "knn_temporal_coherence"),
    ("centered", "radius_gyration"),
    ("centered", "spectral_entropy_norm"),
    ("centered", "effective_rank"),
    ("centered", "participation_ratio"),
    ("centered", "top1_share"),
    ("centered", "two_nn"),
    ("centered", "mle_dim"),
    ("centered", "pca90"),
    ("centered", "local_dim_k"),
    ("scaled", "curvature_mean"),
    ("scaled", "angular_path_length"),
    ("l2", "cos_self_global"),
    ("l2", "angular_path_length"),
    ("raw", "anisotropy_mean_norm"),
    ("raw", "top1_share"),
    ("raw", "effective_rank"),
]


def primary_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for mode, metric in PRIMARY:
        c = f"{mode}.{metric}"
        if c in df.columns:
            cols.append(c)
    return cols


def run_path(model_key: str, corpus_tag: str) -> Path:
    return RAW_DIR / model_key / corpus_tag


def load_table(model_key: str, corpus_tag: str, name: str) -> pd.DataFrame:
    base = run_path(model_key, corpus_tag) / name
    if base.with_suffix(".parquet").exists():
        return pd.read_parquet(base.with_suffix(".parquet"))
    if base.with_suffix(".csv").exists():
        return pd.read_csv(base.with_suffix(".csv"))
    raise FileNotFoundError(f"{base}.parquet|.csv not found")


def load_manifest(model_key: str, corpus_tag: str) -> dict:
    return load_json(run_path(model_key, corpus_tag) / "manifest.json")


def available(model_key: str, corpus_tag: str) -> bool:
    return (run_path(model_key, corpus_tag) / "manifest.json").exists()


def corpus_texts(n_per_domain: int, corpus_seed: int = 0) -> dict[str, str]:
    samples = build_corpus(n_per_domain=n_per_domain, seed=corpus_seed)
    return {s.sample_id: s.text for s in samples}


# ------------------------------------------------------------------ features
def sample_layer_features(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    aggs: tuple[str, ...] = ("mean", "mid", "slope"),
) -> pd.DataFrame:
    """Summarize per-layer metrics into one row per sample.

    mean  : average over all extracted layers
    mid   : value at the layer closest to relative depth 0.5
    slope : least-squares slope against relative depth
    """
    columns = columns or primary_columns(df)
    rows = []
    for sid, g in df.groupby("sample_id", sort=False):
        g = g.sort_values("relative_depth")
        depth = g["relative_depth"].to_numpy(dtype=float)
        rec = {"sample_id": sid, "domain": g["domain"].iloc[0], "split": g["split"].iloc[0], "family": g["family"].iloc[0], "loss": float(g["loss"].iloc[0]) if "loss" in g else np.nan}
        mid_idx = int(np.argmin(np.abs(depth - 0.5)))
        for c in columns:
            vals = pd.to_numeric(g[c], errors="coerce").to_numpy(dtype=float)
            rec[f"{c}::mean"] = float(np.nanmean(vals))
            rec[f"{c}::mid"] = float(vals[mid_idx])
            if len(vals) >= 3 and np.isfinite(vals).sum() >= 3:
                ok = np.isfinite(vals)
                rec[f"{c}::slope"] = float(np.polyfit(depth[ok], vals[ok], 1)[0])
            else:
                rec[f"{c}::slope"] = np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def layer_slice_features(df: pd.DataFrame, layer: int, columns: list[str] | None = None) -> pd.DataFrame:
    columns = columns or primary_columns(df)
    g = df[df["layer"] == layer].copy()
    keep = ["sample_id", "domain", "split", "family"] + columns
    return g[keep].set_index("sample_id")


def feature_matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    X = df[cols].to_numpy(dtype=float)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


# ------------------------------------------------------------------------ CV
def make_classifier(seed: int = 0, C: float = 1.0) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, C=C, random_state=seed)),
        ]
    )


def grouped_cv_score(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    metric: str = "balanced_accuracy",
    seed: int = 0,
    n_splits: int = 5,
) -> float:
    from sklearn.metrics import balanced_accuracy_score, f1_score
    from sklearn.model_selection import cross_val_predict

    n_groups = len(np.unique(groups))
    splits = min(n_splits, n_groups)
    if splits < 2:
        return float("nan")
    cv = GroupKFold(n_splits=splits)
    clf = make_classifier(seed)
    try:
        pred = cross_val_predict(clf, X, y, groups=groups, cv=cv)
    except Exception:
        return float("nan")
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(y, pred))
    if metric == "macro_f1":
        return float(f1_score(y, pred, average="macro"))
    raise ValueError(metric)


def per_class_report(X, y, groups, seed=0) -> pd.DataFrame:
    from sklearn.metrics import classification_report
    from sklearn.model_selection import cross_val_predict

    pred = cross_val_predict(make_classifier(seed), X, y, groups=groups, cv=GroupKFold(n_splits=min(5, len(np.unique(groups)))))
    rep = classification_report(y, pred, output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T.reset_index().rename(columns={"index": "label"})


def median_relative_depth(df: pd.DataFrame) -> float:
    return float(df["relative_depth"].median())


def domain_order(values) -> list[str]:
    present = set(values)
    return [d for d in ALL_DOMAINS if d in present]


def text_domains_only(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["domain"].isin(TEXT_DOMAINS)]

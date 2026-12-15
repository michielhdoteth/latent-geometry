"""Experiment B: how domain geometry evolves through the network.

Per model:
  - per-domain metric profiles with bootstrap CIs over samples;
  - full average linear-CKA matrix between layers (from raw activations);
  - domain separability per layer (silhouette of standardized metrics);
  - reorganization events: adjacent-layer CKA drops plus metric-profile jumps;
  - expansion/contraction phases from effective rank and intrinsic dimension.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import AGG_DIR, RAW_DIR, save_json
from ..metrics.similarity import linear_cka
from ..stats import bootstrap_ci
from .common import available, load_manifest, load_table, primary_columns, text_domains_only

KEY_METRICS = [
    "centered.path_length",
    "centered.mean_step",
    "centered.curvature_mean",
    "centered.angular_path_length",
    "centered.cos_self_global",
    "centered.effective_rank",
    "centered.spectral_entropy_norm",
    "centered.two_nn",
    "centered.pca90",
    "centered.top1_share",
    "raw.anisotropy_mean_norm",
    "scaled.curvature_mean",
    "l2.cos_self_global",
]


def _activation_path(model_key: str, corpus_tag: str, sample_id: str) -> Path:
    return RAW_DIR / model_key / corpus_tag / "activations" / f"{sample_id}.npz"


def _cka_matrices(model_key: str, corpus_tag: str, sample_ids: list[str]) -> list[np.ndarray]:
    mats = []
    for sid in sample_ids:
        p = _activation_path(model_key, corpus_tag, sid)
        if not p.exists():
            continue
        with np.load(p, allow_pickle=True) as z:
            hidden = z["hidden"].astype(np.float32)
        L = hidden.shape[0]
        C = np.eye(L)
        for i in range(L):
            for j in range(i + 1, L):
                C[i, j] = C[j, i] = linear_cka(hidden[i], hidden[j])
        mats.append(C)
    return mats


def _silhouette_per_layer(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    rows = []
    for layer, g in df.groupby("layer"):
        X = g[cols].to_numpy(dtype=float)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        X = StandardScaler().fit_transform(X)
        try:
            s = float(silhouette_score(X, g["domain"].to_numpy()))
        except Exception:
            s = float("nan")
        rows.append({"layer": int(layer), "relative_depth": float(g["relative_depth"].iloc[0]), "silhouette": s})
    return pd.DataFrame(rows)


def run_exp_b(model_key: str, corpus_tag: str = "exploratory", n_cka_samples: int = 5, n_boot: int = 1000) -> dict:
    assert available(model_key, corpus_tag)
    df = text_domains_only(load_table(model_key, corpus_tag, "token_layer_metrics"))
    cols = primary_columns(df)
    out_dir = AGG_DIR / "exp_b" / f"{model_key}_{corpus_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. per-domain metric profiles with bootstrap CIs
    prof_rows = []
    for (domain, layer), g in df.groupby(["domain", "layer"]):
        rec = {"domain": domain, "layer": int(layer), "relative_depth": float(g["relative_depth"].iloc[0]), "n": len(g)}
        for m in KEY_METRICS:
            if m not in g:
                continue
            est, lo, hi = bootstrap_ci(g[m].to_numpy(), n_boot=n_boot)
            rec[f"{m}.mean"] = est
            rec[f"{m}.lo"] = lo
            rec[f"{m}.hi"] = hi
        prof_rows.append(rec)
    profiles = pd.DataFrame(prof_rows)
    profiles.to_csv(out_dir / "domain_layer_profiles.csv", index=False)

    # 2. CKA matrices from raw activations
    sample_ids = []
    for domain, g in df.groupby("domain"):
        sample_ids.extend(sorted(g["sample_id"].unique())[:n_cka_samples])
    mats = _cka_matrices(model_key, corpus_tag, sample_ids)
    if mats:
        C = np.mean(mats, axis=0)
        np.save(out_dir / "cka_mean_matrix.npy", C)
        adj = np.diag(C, k=1)
        cka_profile = pd.DataFrame({"layer_from": np.arange(len(adj)), "cka_adjacent": adj})
        cka_profile["relative_depth"] = cka_profile["layer_from"] / max(len(adj), 1)
    else:
        C = None
        cka_profile = pd.DataFrame(columns=["layer_from", "cka_adjacent", "relative_depth"])
    cka_profile.to_csv(out_dir / "cka_adjacent_profile.csv", index=False)

    # 3. domain separability per layer
    sil = _silhouette_per_layer(df, cols)
    sil.to_csv(out_dir / "domain_separability.csv", index=False)

    # 4. reorganization score: 1 - adjacent CKA and normalized profile jump
    prof = profiles.copy()
    jump = np.zeros(len(sil))
    for m in KEY_METRICS:
        col = f"{m}.mean"
        if col not in prof:
            continue
        pivot = prof.pivot(index="layer", columns="domain", values=col).sort_index()
        # normalize each domain series to unit range before averaging domains
        norm = (pivot - pivot.min()) / (pivot.max() - pivot.min() + 1e-12)
        diff = norm.diff().abs().mean(axis=1).to_numpy()
        jump += np.nan_to_num(diff)
    jump = jump / max(len(KEY_METRICS), 1)
    reorg = pd.DataFrame(
        {
            "layer": sil["layer"].to_numpy(),
            "relative_depth": sil["relative_depth"].to_numpy(),
            "profile_jump": jump,
            "cka_drop": 1 - np.r_[cka_profile["cka_adjacent"].to_numpy(), np.nan][: len(sil)] if len(cka_profile) else np.nan,
        }
    )
    reorg.to_csv(out_dir / "reorganization.csv", index=False)

    summary = {
        "model": model_key,
        "corpus": corpus_tag,
        "n_layers": int(df["layer"].max()),
        "silhouette_by_layer": sil.set_index("layer")["silhouette"].round(4).to_dict(),
        "silhouette_peak_layer": int(sil.loc[sil["silhouette"].idxmax(), "layer"]) if sil["silhouette"].notna().any() else None,
        "mean_adjacent_cka": float(np.nanmean(cka_profile["cka_adjacent"])) if len(cka_profile) else None,
        "min_adjacent_cka": float(np.nanmin(cka_profile["cka_adjacent"])) if len(cka_profile) else None,
        "min_cka_transition": int(np.nanargmin(cka_profile["cka_adjacent"])) if len(cka_profile) else None,
        "max_reorg_layer": int(reorg.loc[reorg["profile_jump"].idxmax(), "layer"]) if len(reorg) else None,
        "profiles_csv": str(out_dir / "domain_layer_profiles.csv"),
        "cka_profile_csv": str(out_dir / "cka_adjacent_profile.csv"),
    }
    save_json(out_dir / "summary.json", summary)
    return summary

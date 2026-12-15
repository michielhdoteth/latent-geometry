"""Instruction tuning: matched base vs instruct comparison.

The pair shares architecture, size, tokenizer and pretraining; only the
post-training differs. Because the tokenizer is identical, token positions
align exactly, so per-layer CKA is computed on identical tokens.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import AGG_DIR, RAW_DIR, save_json
from ..metrics.similarity import linear_cka
from .common import available, load_table, primary_columns, text_domains_only

KEY = [
    "centered.effective_rank",
    "centered.two_nn",
    "centered.curvature_mean",
    "centered.path_length",
    "centered.spectral_entropy_norm",
    "centered.cos_self_global",
    "raw.anisotropy_mean_norm",
    "l2.cos_self_global",
]


def _cka_by_layer(base_key: str, instruct_key: str, corpus_tag: str, max_samples: int = 10) -> pd.DataFrame:
    d_base = RAW_DIR / base_key / corpus_tag / "activations"
    d_inst = RAW_DIR / instruct_key / corpus_tag / "activations"
    sids = sorted(p.stem for p in d_base.glob("*.npz"))[:max_samples]
    rows = []
    for layer in range(100):
        Xs, Ys = [], []
        for sid in sids:
            pb, pi = d_base / f"{sid}.npz", d_inst / f"{sid}.npz"
            if not pb.exists() or not pi.exists():
                continue
            with np.load(pb, allow_pickle=True) as zb, np.load(pi, allow_pickle=True) as zi:
                hb, hi = zb["hidden"].astype(np.float32), zi["hidden"].astype(np.float32)
            if layer >= hb.shape[0] or layer >= hi.shape[0]:
                continue
            Xs.append(hb[layer])
            Ys.append(hi[layer])
        if not Xs:
            break
        rows.append({"layer": layer, "cka": linear_cka(np.concatenate(Xs), np.concatenate(Ys))})
    return pd.DataFrame(rows)


def _silhouette_by_layer(df: pd.DataFrame) -> pd.Series:
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    cols = primary_columns(df)
    out = {}
    for layer, g in df.groupby("layer"):
        X = np.nan_to_num(g[cols].to_numpy(dtype=float))
        try:
            out[int(layer)] = float(silhouette_score(StandardScaler().fit_transform(X), g["domain"].to_numpy()))
        except Exception:
            out[int(layer)] = np.nan
    return pd.Series(out).sort_index()


def compare_base_instruct(base_key: str, instruct_key: str, corpus_tag: str = "instr") -> dict:
    assert available(base_key, corpus_tag) and available(instruct_key, corpus_tag)
    tb = text_domains_only(load_table(base_key, corpus_tag, "token_layer_metrics"))
    ti = text_domains_only(load_table(instruct_key, corpus_tag, "token_layer_metrics"))
    sb = load_table(base_key, corpus_tag, "sample_summary")
    si = load_table(instruct_key, corpus_tag, "sample_summary")
    cka = _cka_by_layer(base_key, instruct_key, corpus_tag)
    sil_b = _silhouette_by_layer(tb)
    sil_i = _silhouette_by_layer(ti)

    depth_b = tb.groupby("relative_depth")[KEY].mean()
    depth_i = ti.groupby("relative_depth")[KEY].mean()
    common = depth_b.index.intersection(depth_i.index)
    delta = (depth_i.loc[common] - depth_b.loc[common]).mean().to_dict()

    loss_b = sb.groupby("domain")["loss"].mean()
    loss_i = si.groupby("domain")["loss"].mean()
    loss_delta = (loss_i - loss_b).to_dict()

    out_dir = AGG_DIR / "exp_instruction"
    out_dir.mkdir(parents=True, exist_ok=True)
    cka.to_csv(out_dir / f"{base_key}__{instruct_key}_cka.csv", index=False)
    pd.DataFrame({"base": sil_b, "instruct": sil_i}).to_csv(out_dir / f"{base_key}__{instruct_key}_silhouette.csv")
    summary = {
        "base": base_key,
        "instruct": instruct_key,
        "corpus": corpus_tag,
        "mean_cka": float(cka["cka"].mean()),
        "min_cka": float(cka["cka"].min()),
        "min_cka_layer": int(cka.loc[cka["cka"].idxmin(), "layer"]),
        "cka_diagonal_by_layer": cka.set_index("layer")["cka"].round(4).to_dict(),
        "mean_loss_delta_instruct_minus_base": float(np.mean(list(loss_delta.values()))),
        "loss_delta_by_domain": {k: round(float(v), 4) for k, v in loss_delta.items()},
        "metric_delta_instruct_minus_base": {k: round(float(v), 5) for k, v in delta.items()},
        "silhouette_peak_base": int(sil_b.idxmax()),
        "silhouette_peak_instruct": int(sil_i.idxmax()),
        "silhouette_mean_base": float(sil_b.mean()),
        "silhouette_mean_instruct": float(sil_i.mean()),
    }
    save_json(out_dir / f"{base_key}__{instruct_key}_summary.json", summary)
    return summary

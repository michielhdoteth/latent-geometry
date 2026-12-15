"""Experiment E: semantic preservation.

For every variant text, extract hidden states once, then represent each text
at each layer by its mean-pooled state. Within-group pairs (same meaning,
different form) are compared against between-group pairs using:
  - cosine similarity of mean-pooled states per layer,
  - Euclidean distance between z-scored trajectory-metric vectors.
A permutation test over group labels evaluates whether within-group
similarity exceeds the between-group distribution.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import AGG_DIR, RAW_DIR, save_json
from ..data.paired import PAIRED, groups
from ..metrics import trajectory_metrics
from ..models.adapter import ModelAdapter
from ..models.registry import Registry
from ..stats import permutation_test


def _extract_paired(model_key: str, max_tokens: int = 64) -> pd.DataFrame:
    spec = Registry.load().get(model_key)
    adapter = ModelAdapter(spec).load()
    out_dir = RAW_DIR / model_key / "paired"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        for v in PAIRED:
            p = out_dir / f"{v.variant_id}.npz"
            enc = adapter.encode(v.text, max_tokens=max_tokens)
            if enc is None:
                continue
            if p.exists():
                with np.load(p, allow_pickle=True) as z:
                    hidden = z["hidden"].astype(np.float32)
            else:
                ex = adapter.extract(enc)
                hidden = ex.hidden
                np.savez(
                    p,
                    hidden=hidden.astype(np.float16),
                    token_ids=enc.token_ids,
                    offsets=enc.offsets,
                    tokens=np.asarray(enc.tokens, dtype=object),
                    loss=np.asarray(ex.loss),
                )
            pooled = hidden.mean(axis=1)  # (L+1, d)
            for layer in range(pooled.shape[0]):
                rows.append(
                    {
                        "variant_id": v.variant_id,
                        "group_id": v.group_id,
                        "relation": v.relation,
                        "form": v.form,
                        "layer": layer,
                        "relative_depth": layer / (pooled.shape[0] - 1),
                        **{f"pooled_{i}": float(x) for i, x in enumerate(pooled[layer])},
                    }
                )
    finally:
        adapter.unload()
    return pd.DataFrame(rows)


def _pairwise_tables(model_key: str, table: pd.DataFrame, relation: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = table[table.relation == relation]
    variants = sub[["variant_id", "group_id"]].drop_duplicates().reset_index(drop=True)
    cos_rows, dist_rows = [], []
    for layer, g in sub.groupby("layer"):
        mat = g.set_index("variant_id")
        cols = [c for c in mat.columns if c.startswith("pooled_")]
        V = mat[cols].to_numpy(dtype=float)
        ids = list(mat.index)
        # Remove the shared mean direction: raw pooled states are dominated by
        # a large common component (anisotropy), which would swamp meaning.
        V = V - V.mean(axis=0, keepdims=True)
        Z = (V - V.mean(axis=0)) / (V.std(axis=0) + 1e-12)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                gi, gj = variants.set_index("variant_id").loc[ids[i], "group_id"], variants.set_index("variant_id").loc[ids[j], "group_id"]
                same = gi == gj
                a, b = V[i], V[j]
                cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
                dist = float(np.linalg.norm(Z[i] - Z[j]))
                cos_rows.append({"layer": int(layer), "same_group": bool(same), "cosine": cos, "relation": relation})
                dist_rows.append({"layer": int(layer), "same_group": bool(same), "metric_distance": dist, "relation": relation})
    return pd.DataFrame(cos_rows), pd.DataFrame(dist_rows)


def run_exp_e(model_key: str, seed: int = 0) -> dict:
    table = _extract_paired(model_key)
    out_dir = AGG_DIR / "exp_e"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.drop(columns=[c for c in table.columns if c.startswith("pooled_")]).to_csv(
        out_dir / f"{model_key}_variants.csv", index=False
    )
    summary: dict[str, dict] = {}
    for relation in sorted(table["relation"].unique()):
        cos, dist = _pairwise_tables(model_key, table, relation)
        if cos.empty:
            continue
        # aggregate to mean per layer, then compare within vs between over layers
        tests = {}
        for name, df, col in (("cosine", cos, "cosine"), ("metric_distance", dist, "metric_distance")):
            a = df[df.same_group][col].to_numpy()
            b = df[~df.same_group][col].to_numpy()
            tests[name] = permutation_test(a, b, n_perm=5000, seed=seed)
        # early/mid/late bands
        bands = {}
        depth = table[["layer", "relative_depth"]].drop_duplicates().set_index("layer")["relative_depth"]
        cos_depth = cos.join(depth, on="layer")
        for name, mask in (("early", cos_depth.relative_depth < 0.34), ("mid", (cos_depth.relative_depth >= 0.34) & (cos_depth.relative_depth < 0.67)), ("late", cos_depth.relative_depth >= 0.67)):
            d = cos_depth[mask]
            bands[name] = permutation_test(d[d.same_group].cosine.to_numpy(), d[~d.same_group].cosine.to_numpy(), n_perm=5000, seed=seed)
        summary[relation] = {"overall": tests, "bands": bands, "n_pairs": int(len(cos))}
        cos.to_csv(out_dir / f"{model_key}_{relation}_cosine_pairs.csv", index=False)
        dist.to_csv(out_dir / f"{model_key}_{relation}_metric_pairs.csv", index=False)
    summary["n_groups"] = len(groups())
    summary["n_variants"] = len(PAIRED)
    save_json(out_dir / f"{model_key}_summary.json", summary)
    return summary

"""Analysis of generation trajectories (type C) against token trajectories.

Generation trajectories are the hidden states of autoregressively generated
positions within a layer. They are a different object from token trajectories
over an input, so the two are compared, never merged: the same domain,
relative depth and metric are matched, and the difference is reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import AGG_DIR, save_json
from .common import available, load_table

GEN_KEYS = [
    "centered.path_length",
    "centered.mean_step",
    "centered.curvature_mean",
    "centered.effective_rank",
    "centered.two_nn",
    "centered.spectral_entropy_norm",
    "l2.cos_self_global",
    "raw.anisotropy_mean_norm",
]
GRID = np.round(np.arange(0.0, 1.0001, 0.1), 2)


def _profile(df: pd.DataFrame, value_cols: list[str], by: list[str]) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(by):
        g = g.sort_values("relative_depth")
        depth = g["relative_depth"].to_numpy(float)
        rec = dict(zip(by, keys if isinstance(keys, tuple) else (keys,)))
        for c in value_cols:
            vals = pd.to_numeric(g[c], errors="coerce").to_numpy(float)
            ok = np.isfinite(vals)
            if ok.sum() >= 2:
                rec[c] = np.interp(GRID, depth[ok], vals[ok]).tolist()
        rows.append(rec)
    return pd.DataFrame(rows)


def analyze_generation(model_key: str, corpus_tag: str = "exploratory") -> dict:
    assert available(model_key, corpus_tag)
    gen = load_table(model_key, corpus_tag, "generation_metrics")
    tok = load_table(model_key, corpus_tag, "token_layer_metrics")
    keys = [k for k in GEN_KEYS if k in gen and k in tok]
    gen_prof = _profile(gen, keys, ["domain"])
    tok_prof = _profile(tok, keys, ["domain"])
    out_dir = AGG_DIR / "exp_gen"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for domain in sorted(set(gen_prof.domain) & set(tok_prof.domain)):
        g = gen_prof[gen_prof.domain == domain].iloc[0]
        t = tok_prof[tok_prof.domain == domain].iloc[0]
        for k in keys:
            gv, tv = np.asarray(g[k]), np.asarray(t[k])
            rows.append(
                {
                    "domain": domain,
                    "metric": k,
                    "gen_mean": float(gv.mean()),
                    "tok_mean": float(tv.mean()),
                    "diff_gen_minus_tok": float(gv.mean() - tv.mean()),
                    "profile_corr": float(np.corrcoef(gv, tv)[0, 1]) if gv.std() > 0 and tv.std() > 0 else np.nan,
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / f"{model_key}_{corpus_tag}_gen_vs_tok.csv", index=False)
    summary = {
        "model": model_key,
        "corpus": corpus_tag,
        "n_generation_rows": int(len(gen)),
        "n_domains": int(gen["domain"].nunique()),
        "n_generated_tokens": int(gen["n_generated"].max()) if "n_generated" in gen else None,
        "mean_profile_corr": float(table["profile_corr"].mean(skipna=True)),
        "per_metric": table.groupby("metric")[["gen_mean", "tok_mean", "diff_gen_minus_tok", "profile_corr"]].mean().round(4).to_dict(orient="index"),
    }
    save_json(out_dir / f"{model_key}_{corpus_tag}_summary.json", summary)
    return summary

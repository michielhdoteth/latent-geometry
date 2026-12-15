"""Experiment C: cross-generational comparison on a common relative-depth grid.

Metrics here are dimensionless or bounded by the fixed token length T, so
they can be compared across models with different hidden dimensions. Raw
Euclidean distances are never compared across models.

For each model and domain, per-layer metric profiles are interpolated onto
a common relative-depth grid (layer / n_layers) and averaged over samples.
Pairwise model comparisons use independent-sample permutation tests with
BH correction, and domain-signature reproducibility is measured by the
Spearman rank agreement of domain profiles between models plus a Mantel
test on domain-domain geometry distance matrices.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..config import AGG_DIR, save_json
from ..stats import bh_correction, permutation_test
from .common import available, load_table, text_domains_only

GRID = np.round(np.arange(0.0, 1.0001, 0.1), 2)

DIMENSIONLESS = [
    "centered.curvature_mean",
    "centered.angular_path_length",
    "centered.mean_turn_angle",
    "centered.path_efficiency",
    "centered.determinism",
    "centered.recurrence_rate",
    "centered.knn_temporal_coherence",
    "centered.spectral_entropy_norm",
    "centered.top1_share",
    "centered.two_nn",
    "centered.pca90",
    "centered.local_dim_k",
    "centered.effective_rank",
    "centered.participation_ratio",
    "l2.cos_self_global",
    "l2.angular_path_length",
    "raw.anisotropy_mean_norm",
]


def _profiles(model_key: str, corpus_tag: str) -> pd.DataFrame:
    df = text_domains_only(load_table(model_key, corpus_tag, "token_layer_metrics"))
    rows = []
    for (domain, sid), g in df.groupby(["domain", "sample_id"]):
        g = g.sort_values("relative_depth")
        depth = g["relative_depth"].to_numpy(dtype=float)
        for m in DIMENSIONLESS:
            if m not in g:
                continue
            vals = pd.to_numeric(g[m], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(vals)
            if ok.sum() < 2:
                continue
            interp = np.interp(GRID, depth[ok], vals[ok])
            for d, v in zip(GRID, interp):
                rows.append({"model": model_key, "domain": domain, "sample_id": sid, "depth": float(d), "metric": m, "value": float(v)})
    return pd.DataFrame(rows)


def run_matched_cka(
    model_a: str,
    model_b: str,
    corpus_tag: str = "exploratory",
    n_samples: int = 8,
    grid: np.ndarray | None = None,
) -> dict:
    """Cross-model linear CKA on character-span matched tokens.

    Each model keeps its own tokenization; only token pairs covering the same
    characters (span IoU >= 0.5) enter the CKA. Layers are matched by
    relative depth, never by index.
    """
    from ..config import RAW_DIR, save_json
    from ..metrics.alignment import match_token_spans
    from ..metrics.similarity import linear_cka

    grid = grid if grid is not None else np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    act_a = RAW_DIR / model_a / corpus_tag / "activations"
    act_b = RAW_DIR / model_b / corpus_tag / "activations"
    sample_ids = sorted(p.stem for p in act_a.glob("*.npz"))[:n_samples]
    data = []
    for sid in sample_ids:
        pa, pb = act_a / f"{sid}.npz", act_b / f"{sid}.npz"
        if not pa.exists() or not pb.exists():
            continue
        with np.load(pa, allow_pickle=True) as za, np.load(pb, allow_pickle=True) as zb:
            data.append(
                {
                    "hidden_a": za["hidden"].astype(np.float32),
                    "off_a": za["offsets"],
                    "hidden_b": zb["hidden"].astype(np.float32),
                    "off_b": zb["offsets"],
                }
            )
    if not data:
        raise FileNotFoundError("no shared samples")

    La, Lb = data[0]["hidden_a"].shape[0] - 1, data[0]["hidden_b"].shape[0] - 1
    matrix = np.full((len(grid), len(grid)), np.nan)
    match_stats = []
    for i, da in enumerate(grid):
        for j, db in enumerate(grid):
            la, lb = int(round(da * La)), int(round(db * Lb))
            Xs, Ys = [], []
            for item in data:
                pairs = match_token_spans(item["off_a"], item["off_b"])
                if len(pairs) < 4:
                    continue
                ia = [p[0] for p in pairs]
                ib = [p[1] for p in pairs]
                Xs.append(item["hidden_a"][la][ia])
                Ys.append(item["hidden_b"][lb][ib])
                if i == j:
                    match_stats.append(len(pairs) / max(len(item["off_a"]), 1))
            if Xs:
                matrix[i, j] = linear_cka(np.concatenate(Xs), np.concatenate(Ys))
    out_dir = AGG_DIR / "exp_c"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(matrix, index=[f"A@{d:.2f}" for d in grid], columns=[f"B@{d:.2f}" for d in grid])
    df.to_csv(out_dir / f"matched_cka_{model_a}__{model_b}_{corpus_tag}.csv")
    summary = {
        "model_a": model_a,
        "model_b": model_b,
        "n_samples": len(data),
        "layers_a": La,
        "layers_b": Lb,
        "relative_depth_grid": grid.tolist(),
        "cka_matrix": matrix.round(4).tolist(),
        "diagonal_cka": [float(matrix[k, k]) for k in range(len(grid))],
        "mean_matched_token_fraction": float(np.mean(match_stats)) if match_stats else None,
    }
    save_json(out_dir / f"matched_cka_{model_a}__{model_b}_{corpus_tag}.json", summary)
    return summary


def run_exp_c(model_keys: list[str], corpus_tag: str = "exploratory", seed: int = 0) -> dict:
    keys = [k for k in model_keys if available(k, corpus_tag)]
    prof = pd.concat([_profiles(k, corpus_tag) for k in keys], ignore_index=True)
    out_dir = AGG_DIR / "exp_c"
    out_dir.mkdir(parents=True, exist_ok=True)
    prof.to_csv(out_dir / f"profiles_{corpus_tag}.csv", index=False)

    # average over depth and samples per (model, domain, metric)
    mean_profile = prof.groupby(["model", "domain", "metric"])["value"].mean().reset_index()

    pair_results: dict[str, dict] = {}
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            pair = f"{a}__vs__{b}"
            tests = {}
            per_domain = {}
            for domain in sorted(mean_profile["domain"].unique()):
                rows = []
                for m in DIMENSIONLESS:
                    va = mean_profile[(mean_profile.model == a) & (mean_profile.domain == domain) & (mean_profile.metric == m)]["value"].to_numpy()
                    vb = mean_profile[(mean_profile.model == b) & (mean_profile.domain == domain) & (mean_profile.metric == m)]["value"].to_numpy()
                    if va.size and vb.size:
                        rows.append({"metric": m, **permutation_test(va, vb, n_perm=2000, seed=seed)})
                if rows:
                    r = pd.DataFrame(rows)
                    r["q_value"] = bh_correction(r["p_value"].to_numpy())
                    per_domain[domain] = r.to_dict(orient="records")
            # rank agreement of domains per metric
            rho = []
            for m in DIMENSIONLESS:
                pa = mean_profile[(mean_profile.model == a) & (mean_profile.metric == m)].set_index("domain")["value"]
                pb = mean_profile[(mean_profile.model == b) & (mean_profile.metric == m)].set_index("domain")["value"]
                common = sorted(set(pa.index) & set(pb.index))
                if len(common) >= 5:
                    r, p = spearmanr(pa.loc[common], pb.loc[common])
                    rho.append({"metric": m, "spearman": float(r), "p_value": float(p), "n_domains": len(common)})
            rho_df = pd.DataFrame(rho)
            if len(rho_df):
                rho_df["q_value"] = bh_correction(rho_df["p_value"].to_numpy())
            pair_results[pair] = {
                "per_domain_tests": per_domain,
                "domain_rank_agreement": rho_df.to_dict(orient="records") if len(rho_df) else [],
                "mean_spearman": float(rho_df["spearman"].mean()) if len(rho_df) else None,
            }

    # Mantel-style test: domain-domain distance matrices from standardized metrics
    def domain_distance(model: str) -> tuple[list[str], np.ndarray]:
        pivot = mean_profile[mean_profile.model == model].pivot_table(index="domain", columns="metric", values="value")
        Z = (pivot - pivot.mean()) / (pivot.std() + 1e-12)
        names = list(pivot.index)
        D = np.linalg.norm(Z.to_numpy()[:, None, :] - Z.to_numpy()[None, :, :], axis=-1)
        return names, np.nan_to_num(D)

    mantel: dict[str, dict] = {}
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            na, Da = domain_distance(a)
            nb, Db = domain_distance(b)
            common = sorted(set(na) & set(nb))
            ia, ib = [na.index(c) for c in common], [nb.index(c) for c in common]
            A, B = Da[np.ix_(ia, ia)], Db[np.ix_(ib, ib)]
            tri = np.triu_indices(len(common), k=1)
            obs = float(np.corrcoef(A[tri], B[tri])[0, 1])
            rng = np.random.default_rng(seed)
            null = []
            for _ in range(2000):
                perm = rng.permutation(len(common))
                Bp = B[np.ix_(perm, perm)]
                null.append(np.corrcoef(A[tri], Bp[tri])[0, 1])
            null = np.array(null)
            mantel[f"{a}__vs__{b}"] = {
                "mantel_r": obs,
                "p_value": float((1 + np.sum(null >= obs)) / (len(null) + 1)),
                "n_domains": len(common),
            }

    summary = {
        "models": keys,
        "corpus": corpus_tag,
        "relative_depth_grid": GRID.tolist(),
        "pairwise": pair_results,
        "mantel": mantel,
    }
    save_json(out_dir / f"summary_{corpus_tag}.json", summary)
    return summary

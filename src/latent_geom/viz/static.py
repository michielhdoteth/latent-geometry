"""Static scientific figures generated from experimental result tables."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from ..config import AGG_DIR, FIGURES_DIR, RAW_DIR, load_json
from .projections import fit_pca
from .style import BG, GRID, MUTED, PANEL, TEXT, apply_style, domain_color, save


# ------------------------------------------------------------------ domain PCA
def domain_pca_figure(model_key: str, layer: int, corpus_tag: str = "exploratory", max_per_domain: int = 8) -> Path:
    apply_style()
    act_dir = RAW_DIR / model_key / corpus_tag / "activations"
    by_domain: dict[str, list[np.ndarray]] = {}
    for p in sorted(act_dir.glob("*.npz")):
        domain = p.name.split("-")[0]
        if len(by_domain.setdefault(domain, [])) >= max_per_domain:
            continue
        with np.load(p, allow_pickle=True) as z:
            hidden = z["hidden"].astype(np.float32)
        if layer < hidden.shape[0]:
            by_domain[domain].append(hidden[layer])
    if not by_domain:
        raise FileNotFoundError(f"no activations in {act_dir}")
    proj = fit_pca([np.concatenate(v) for v in by_domain.values()], n_components=2)
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    handles = []
    for domain in sorted(by_domain):
        P = proj.transform(np.concatenate(by_domain[domain]))
        ax.scatter(P[:, 0], P[:, 1], s=7, alpha=0.55, color=domain_color(domain), linewidths=0)
        handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor=domain_color(domain), markersize=6, label=domain))
    ev = proj.explained_variance_ratio
    ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}% var)")
    ax.set_title(f"{model_key} | layer {layer} | shared PCA across domains")
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, labelcolor=TEXT)
    ax.grid(alpha=0.35)
    out = FIGURES_DIR / f"pca_domains_{model_key}_L{layer}.svg"
    save(fig, out)
    return out


# --------------------------------------------------------------- metric profiles
def metric_profile_figure(model_key: str, corpus_tag: str = "exploratory", metric: str = "centered.effective_rank") -> Path:
    apply_style()
    path = AGG_DIR / "exp_b" / f"{model_key}_{corpus_tag}" / "domain_layer_profiles.csv"
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for domain, g in df.groupby("domain"):
        g = g.sort_values("relative_depth")
        col, lo, hi = f"{metric}.mean", f"{metric}.lo", f"{metric}.hi"
        if col not in g:
            continue
        ax.plot(g.relative_depth, g[col], color=domain_color(domain), label=domain, lw=1.3)
        ax.fill_between(g.relative_depth, g[lo], g[hi], color=domain_color(domain), alpha=0.10, lw=0)
    ax.set_xlabel("relative depth")
    ax.set_ylabel(metric)
    ax.set_title(f"{model_key} | {metric} by domain (mean, bootstrap 95% CI)")
    ax.legend(ncol=4, fontsize=7.5, loc="best", labelcolor=TEXT)
    out = FIGURES_DIR / f"profile_{model_key}_{metric.replace('.', '_')}.svg"
    save(fig, out)
    return out


# -------------------------------------------------------------------- CKA matrix
def cka_matrix_figure(model_key: str, corpus_tag: str = "exploratory") -> Path:
    apply_style()
    C = np.load(AGG_DIR / "exp_b" / f"{model_key}_{corpus_tag}" / "cka_mean_matrix.npy")
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(C, cmap="magma", vmin=0, vmax=1)
    ax.set_xlabel("layer")
    ax.set_ylabel("layer")
    ax.set_title(f"{model_key} | mean linear CKA between layers")
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.outline.set_visible(False)
    out = FIGURES_DIR / f"cka_{model_key}.svg"
    save(fig, out)
    return out


# ---------------------------------------------------------------- separability
def separability_figure(model_keys: list[str], corpus_tag: str = "exploratory") -> Path:
    apply_style()
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for i, m in enumerate(model_keys):
        p = AGG_DIR / "exp_b" / f"{m}_{corpus_tag}" / "domain_separability.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        ax.plot(df.relative_depth, df.silhouette, label=m, color=["#7cc4ff", "#7ee0a3", "#e8a0bf", "#f2c66d"][i % 4])
    ax.set_xlabel("relative depth")
    ax.set_ylabel("domain silhouette")
    ax.set_title("Domain separability of metric space by depth")
    ax.legend(fontsize=8, labelcolor=TEXT)
    out = FIGURES_DIR / "domain_separability.svg"
    save(fig, out)
    return out


# ------------------------------------------------------------------- exp A bars
def experiment_a_figure(model_key: str, corpus_tag: str = "exploratory") -> Path:
    apply_style()
    path = AGG_DIR / "exp_a" / f"{model_key}_{corpus_tag}.json"
    data = load_json(path)
    names = ["surface", "lexical", "geometry", "layer_geometry", "surface+geometry"]
    vals = [data[n]["score"] for n in names]
    nulls = [data[n]["null_mean"] for n in names]
    pvals = [data[n]["p_value"] for n in names]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(names))
    ax.bar(x - 0.18, vals, 0.36, color="#7cc4ff", label="observed balanced accuracy")
    ax.bar(x + 0.18, nulls, 0.36, color="#3a4354", label="label-permutation null (mean)")
    for i, (v, p) in enumerate(zip(vals, pvals)):
        ax.text(i - 0.18, v + 0.015, f"{v:.2f}\np={p:.3f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("balanced accuracy (8 domains)")
    ax.set_title(f"{model_key} | Experiment A: domain predictability by feature set")
    ax.legend(fontsize=8, loc="upper right", labelcolor=TEXT)
    ax.axhline(1 / 8, color=MUTED, ls=":", lw=0.8)
    out = FIGURES_DIR / f"exp_a_{model_key}.svg"
    save(fig, out)
    return out


# ------------------------------------------------------------- perturbation map
def perturbation_figure(model_key: str) -> Path:
    apply_style()
    path = RAW_DIR / model_key / "perturbation" / "perturbation_metrics.csv"
    df = pd.read_csv(path)
    metrics = [c for c in df.columns if c.startswith("delta.") and c != "delta.loss"][:8]
    piv = df[df.variant != "base"].groupby("variant")[metrics].mean()
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    im = ax.imshow(piv.to_numpy(), cmap="coolwarm", aspect="auto")
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([m.replace("delta.", "").replace("centered.", "c:") for m in metrics], rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index)
    ax.set_title(f"{model_key} | mean geometric change under perturbation")
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.outline.set_visible(False)
    out = FIGURES_DIR / f"perturbation_{model_key}.svg"
    save(fig, out)
    return out


# --------------------------------------------------------------- ablation figure
def ablation_figure(model_key: str) -> Path:
    apply_style()
    d = load_json(AGG_DIR / "exp_g" / f"{model_key}_ablation.json")
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    names = ["PC1", "PC2", "random (mean)"]
    vals = [d["delta_pc1"], d["delta_pc2"], d["delta_random_mean"]]
    errs = [
        [d["delta_pc1"] - d["delta_pc1_ci"][0], d["delta_pc1_ci"][1] - d["delta_pc1"]],
        [0, 0],
        [d["delta_random_mean"] - d["delta_random_ci"][0], d["delta_random_ci"][1] - d["delta_random_mean"]],
    ]
    colors = ["#e8a0bf", "#7cc4ff", "#5a6478"]
    for i, (v, e, c) in enumerate(zip(vals, errs, colors)):
        ax.bar(i, v, color=c, width=0.55)
        ax.errorbar(i, v, yerr=np.array(e).reshape(2, 1), color=TEXT, capsize=3, lw=0.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(names)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel("loss increase vs baseline")
    ax.set_title(f"{model_key} | ablation at layer {d['layer']} (depth {d['relative_depth']:.2f})")
    out = FIGURES_DIR / f"ablation_{model_key}.svg"
    save(fig, out)
    return out


# ------------------------------------------------------------ semantic alignment
def semantic_alignment_figure() -> Path:
    """Within-group cosine effect (Cliff's delta) by equivalence type and model."""
    apply_style()
    models = sorted(p.name.replace("_summary.json", "") for p in (AGG_DIR / "exp_e").glob("*_summary.json"))
    relations = ["format", "paraphrase", "translation"]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    width = 0.8 / max(len(models), 1)
    x = np.arange(len(relations))
    palette = ["#7cc4ff", "#7ee0a3", "#e8a0bf", "#f2c66d"]
    for i, m in enumerate(models):
        d = load_json(AGG_DIR / "exp_e" / f"{m}_summary.json")
        vals = [d[r]["overall"]["cosine"]["effect"] if r in d else np.nan for r in relations]
        ax.bar(x + i * width, vals, width, color=palette[i % len(palette)], label=m)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x + 0.4 - width / 2)
    ax.set_xticklabels(relations)
    ax.set_ylabel("Cliff's delta, within-group cosine")
    ax.set_title("Semantic alignment by equivalence type")
    ax.legend(fontsize=8, labelcolor=TEXT)
    out = FIGURES_DIR / "semantic_alignment.svg"
    save(fig, out)
    return out


# ------------------------------------------------------------- curvature heatmap
def _metric_heatmap(model_key: str, metric: str, corpus_tag: str, fname: str, title: str) -> Path:
    apply_style()
    df = pd.read_csv(AGG_DIR / "exp_b" / f"{model_key}_{corpus_tag}" / "domain_layer_profiles.csv")
    col = f"{metric}.mean"
    pivot = df.pivot(index="domain", columns="layer", values=col).sort_index()
    Z = (pivot - pivot.mean(axis=1).to_numpy()[:, None]) / (pivot.std(axis=1).to_numpy()[:, None] + 1e-12)
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    im = ax.imshow(Z.to_numpy(), cmap="magma", aspect="auto")
    ax.set_yticks(range(len(Z.index)))
    ax.set_yticklabels(Z.index)
    ax.set_xticks(range(len(Z.columns)))
    ax.set_xticklabels([int(c) for c in Z.columns], fontsize=7)
    ax.set_xlabel("layer")
    ax.set_title(f"{model_key} | {title} (z-scored within domain)")
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.outline.set_visible(False)
    out = FIGURES_DIR / fname
    save(fig, out)
    return out


def curvature_heatmap_figure(model_key: str, corpus_tag: str = "exploratory") -> Path:
    """Domain x layer heatmap of standardized curvature."""
    return _metric_heatmap(model_key, "centered.curvature_mean", corpus_tag, f"curvature_heatmap_{model_key}.svg", "curvature by domain and layer")


def displacement_heatmap_figure(model_key: str, corpus_tag: str = "exploratory") -> Path:
    """Domain x layer heatmap of standardized step displacement."""
    return _metric_heatmap(model_key, "centered.mean_step", corpus_tag, f"displacement_heatmap_{model_key}.svg", "mean displacement by domain and layer")


# ------------------------------------------------------------- training dynamics
def training_dynamics_figure(metric: str = "centered.effective_rank", base: str = "pythia-160m") -> Path:
    """Depth profile of a metric at each training checkpoint."""
    apply_style()
    path = AGG_DIR / "exp_d" / f"{base}_training_profiles.csv"
    df = pd.read_csv(path)
    sub = df[df.metric == metric]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    steps = sorted(sub.step.unique())
    cmap = plt.get_cmap("viridis")
    for i, step in enumerate(steps):
        g = sub[sub.step == step].sort_values("depth")
        ax.plot(g.depth, g.value, color=cmap(i / max(len(steps) - 1, 1)), label=f"step {int(step):,}")
    ax.set_xlabel("relative depth")
    ax.set_ylabel(metric)
    ax.set_title(f"{base} | {metric} during pretraining")
    ax.legend(fontsize=8, labelcolor=TEXT)
    out = FIGURES_DIR / f"training_dynamics_{base}_{metric.replace('.', '_')}.svg"
    save(fig, out)
    return out


# --------------------------------------------------------------------- UMAP
def umap_domain_figure(model_key: str, layer: int = 6, corpus_tag: str = "exploratory", max_per_domain: int = 6) -> Path:
    """Secondary exploratory projection (UMAP) of token states at one layer."""
    apply_style()
    act_dir = RAW_DIR / model_key / corpus_tag / "activations"
    by_domain: dict[str, list[np.ndarray]] = {}
    for p in sorted(act_dir.glob("*.npz")):
        domain = p.name.split("-")[0]
        if len(by_domain.setdefault(domain, [])) >= max_per_domain:
            continue
        with np.load(p, allow_pickle=True) as z:
            hidden = z["hidden"].astype(np.float32)
        by_domain[domain].append(hidden[layer])
    X = np.concatenate([np.concatenate(v) for v in by_domain.values()])
    from .projections import fit_umap

    emb, reducer = fit_umap(X, n_components=2, n_neighbors=25, min_dist=0.1)
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    handles = []
    start = 0
    for domain in sorted(by_domain):
        n = sum(len(v) for v in by_domain[domain])
        ax.scatter(emb[start : start + n, 0], emb[start : start + n, 1], s=6, alpha=0.5, color=domain_color(domain), linewidths=0)
        handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor=domain_color(domain), markersize=6, label=domain))
        start += n
    ax.set_title(f"{model_key} | layer {layer} | UMAP (exploratory; distances approximate)")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, labelcolor=TEXT)
    out = FIGURES_DIR / f"umap_domains_{model_key}_L{layer}.svg"
    save(fig, out)
    return out


# ------------------------------------------------------- cross-generational
def crossgen_profile_figure(metric: str = "centered.effective_rank", corpus_tag: str = "exploratory") -> Path:
    """Mean relative-depth profile per model on a common grid (Exp C data)."""
    apply_style()
    path = AGG_DIR / "exp_c" / f"profiles_{corpus_tag}.csv"
    df = pd.read_csv(path)
    sub = df[df.metric == metric]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for i, (model, g) in enumerate(sub.groupby("model")):
        prof = g.groupby("depth")["value"].mean().sort_index()
        ax.plot(prof.index, prof.values, label=model, color=["#7cc4ff", "#7ee0a3", "#e8a0bf", "#f2c66d"][i % 4])
    ax.set_xlabel("relative depth")
    ax.set_ylabel(metric)
    ax.set_title(f"Cross-generational profile: {metric}")
    ax.legend(fontsize=8, labelcolor=TEXT)
    out = FIGURES_DIR / f"crossgen_{metric.replace('.', '_')}.svg"
    save(fig, out)
    return out


# ------------------------------------------------------- instruction tuning
def instruction_tuning_figure() -> Path:
    """Per-layer CKA and domain loss change for the matched base/instruct pair."""
    apply_style()
    cka = pd.read_csv(AGG_DIR / "exp_instruction" / "qwen2.5-0.5b__qwen2.5-0.5b-instruct_cka.csv")
    sil = pd.read_csv(AGG_DIR / "exp_instruction" / "qwen2.5-0.5b__qwen2.5-0.5b-instruct_silhouette.csv", index_col=0)
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.8))
    ax = axs[0]
    ax.plot(cka.layer / cka.layer.max(), cka.cka, color="#7cc4ff")
    ax.set_xlabel("relative depth")
    ax.set_ylabel("linear CKA (base vs instruct)")
    ax.set_ylim(min(0.975, cka.cka.min() - 0.005), 1.0005)
    ax.set_title("Matched pair: representation similarity")
    ax = axs[1]
    ax.plot(sil.index / sil.index.max(), sil["base"], label="base", color="#7ee0a3")
    ax.plot(sil.index / sil.index.max(), sil["instruct"], label="instruct", color="#e8a0bf")
    ax.set_xlabel("relative depth")
    ax.set_ylabel("domain silhouette")
    ax.set_title("Domain separability")
    ax.legend(fontsize=8, labelcolor=TEXT)
    out = FIGURES_DIR / "instruction_tuning_qwen2.5-0.5b.svg"
    save(fig, out)
    return out


# ------------------------------------------------------------------- discovery
def generate_all_available() -> list[Path]:
    outs: list[Path] = []
    fig_dir = FIGURES_DIR
    fig_dir.mkdir(parents=True, exist_ok=True)
    for model_dir in RAW_DIR.iterdir() if RAW_DIR.exists() else []:
        m = model_dir.name
        if (AGG_DIR / "exp_b" / f"{m}_exploratory" / "domain_layer_profiles.csv").exists():
            outs.append(metric_profile_figure(m))
            outs.append(cka_matrix_figure(m))
            outs.append(domain_pca_figure(m, layer=6))
            outs.append(curvature_heatmap_figure(m))
            try:
                outs.append(umap_domain_figure(m))
            except Exception:
                pass
        if (AGG_DIR / "exp_a" / f"{m}_exploratory.json").exists():
            outs.append(experiment_a_figure(m))
        if (RAW_DIR / m / "perturbation" / "perturbation_metrics.csv").exists():
            outs.append(perturbation_figure(m))
        if (AGG_DIR / "exp_g" / f"{m}_ablation.json").exists():
            outs.append(ablation_figure(m))
    keys = [d.name for d in (AGG_DIR / "exp_b").iterdir() if d.is_dir()] if (AGG_DIR / "exp_b").exists() else []
    models = sorted({k.rsplit("_", 1)[0] for k in keys})
    if len(models) >= 2:
        outs.append(separability_figure(models))
    if (AGG_DIR / "exp_e").exists() and list((AGG_DIR / "exp_e").glob("*_summary.json")):
        outs.append(semantic_alignment_figure())
    if (AGG_DIR / "exp_c" / f"profiles_exploratory.csv").exists():
        outs.append(crossgen_profile_figure())
    return outs

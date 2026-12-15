"""Cross-lingual layer-evolution animation.

The same idea in several languages is passed through each model once. At
every layer the token states of each language variant are mean-pooled, the
layer's shared mean direction is removed (anisotropy control), and the
resulting vectors are compared by cosine similarity and projected for
display.

Each model gets its OWN PCA coordinate system: hidden spaces of different
dimensions and scales are never placed in a shared basis. The two panels are
therefore qualitative views, while the numeric readout (mean pairwise cosine
after centering) is computed in the original representation space.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation

from ..config import ANIMATIONS_DIR, FIGURES_DIR, RAW_DIR
from ..data.paired import PAIRED, groups
from .projections import fit_pca
from .style import BG, GRID, MUTED, PANEL, TEXT, apply_style, save

LANG_LABELS = {"en": "English", "es": "Spanish", "fr": "French", "de": "German"}
LANG_COLORS = {"en": "#7cc4ff", "es": "#f2c66d", "fr": "#7ee0a3", "de": "#e8a0bf"}


def _paired_dir(model_key: str) -> Path:
    return RAW_DIR / model_key / "paired"


def _load_variant(model_key: str, variant_id: str) -> np.ndarray | None:
    p = _paired_dir(model_key) / f"{variant_id}.npz"
    if not p.exists():
        return None
    with np.load(p, allow_pickle=True) as z:
        return z["hidden"].astype(np.float32)  # (L+1, T, d)


def global_layer_means(model_key: str) -> np.ndarray:
    """Mean state per layer over every paired text (streamed, not kept)."""
    total = None
    count = 0
    for v in PAIRED:
        h = _load_variant(model_key, v.variant_id)
        if h is None:
            continue
        s = h.sum(axis=1, dtype=np.float64)  # (L+1, d)
        total = s if total is None else total + s
        count += h.shape[1]
    if total is None:
        raise FileNotFoundError(f"no paired activations for {model_key}")
    return (total / max(count, 1)).astype(np.float32)


def language_layer_states(model_key: str, group_id: str, layer_mean: np.ndarray | None = None) -> tuple[list[str], np.ndarray]:
    """Centered mean-pooled states (V, L+1, d) for each language of a group."""
    variants = [v for v in groups()[group_id] if v.form in LANG_LABELS]
    if len(variants) < 3:
        raise ValueError(f"group {group_id} has fewer than 3 language variants")
    mean = global_layer_means(model_key) if layer_mean is None else layer_mean
    langs, states = [], []
    for v in variants:
        h = _load_variant(model_key, v.variant_id)
        if h is None:
            continue
        pooled = h.mean(axis=1)  # (L+1, d)
        states.append(pooled - mean)
        langs.append(v.form)
    return langs, np.stack(states, axis=0)  # (V, L+1, d)


def similarity_profile(model_key: str, group_id: str) -> pd.DataFrame:
    """Mean and minimum pairwise cosine between languages at every layer."""
    langs, S = language_layer_states(model_key, group_id)
    V, L, _ = S.shape
    rows = []
    for layer in range(L):
        X = S[:, layer, :]
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        C = X @ X.T
        iu = np.triu_indices(V, k=1)
        rows.append({"layer": layer, "relative_depth": layer / (L - 1), "mean_pairwise_cos": float(C[iu].mean()), "min_pairwise_cos": float(C[iu].min())})
    return pd.DataFrame(rows)


def _interpolated_projection(S: np.ndarray, n_frames: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project (V, L+1, d) with a shared PCA basis and interpolate over depth."""
    V, L, d = S.shape
    proj = fit_pca(S.reshape(V * L, d), n_components=3)
    P = proj.transform(S.reshape(V * L, d)).reshape(V, L, 3)
    depths = np.arange(L) / (L - 1)
    frames = np.linspace(0.0, 1.0, n_frames)
    interp = np.empty((V, n_frames, 3))
    for v in range(V):
        for c in range(3):
            interp[v, :, c] = np.interp(frames, depths, P[v, :, c])
    return interp, proj.explained_variance_ratio, frames


def _ffmpeg_path() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def animate_crosslingual(
    model_keys: list[str],
    group_id: str = "translation_research",
    out_name: str | None = None,
    fps: int = 10,
    n_frames: int = 60,
) -> Path:
    apply_style()
    panels = []
    for m in model_keys:
        langs, S = language_layer_states(m, group_id)
        interp, ev, frames = _interpolated_projection(S, n_frames)
        sim = similarity_profile(m, group_id)
        panels.append({"model": m, "langs": langs, "interp": interp, "ev": ev, "frames": frames, "sim": sim})

    n = len(panels)
    fig = plt.figure(figsize=(7.4 * n, 6.6), dpi=110)
    fig.patch.set_facecolor(BG)
    fig.text(0.04, 0.955, f"One idea, four languages, through every layer: {group_id.replace('_', ' ')}", color=TEXT, fontsize=15)
    fig.text(0.04, 0.923, "token states mean-pooled per layer, layer mean removed; each model in its own PCA basis", color=MUTED, fontsize=9)
    axes = []
    for i, panel in enumerate(panels):
        ax = fig.add_axes([0.04 + i * (0.94 / n), 0.10, 0.88 / n, 0.74], projection="3d")
        ax.set_facecolor(PANEL)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor(PANEL)
            axis.pane.set_edgecolor(GRID)
            axis._axinfo["grid"]["color"] = GRID
            axis._axinfo["grid"]["linewidth"] = 0.5
        ax.tick_params(colors=MUTED, labelsize=6)
        ax.set_xlabel("PC1", color=MUTED, fontsize=7)
        ax.set_ylabel("PC2", color=MUTED, fontsize=7)
        ax.set_zlabel("PC3", color=MUTED, fontsize=7)
        allp = panel["interp"].reshape(-1, 3)
        pad = 0.08 * (allp.max(axis=0) - allp.min(axis=0) + 1e-9)
        ax.set_xlim(allp[:, 0].min() - pad[0], allp[:, 0].max() + pad[0])
        ax.set_ylim(allp[:, 1].min() - pad[1], allp[:, 1].max() + pad[1])
        ax.set_zlim(allp[:, 2].min() - pad[2], allp[:, 2].max() + pad[2])
        ax.view_init(elev=18, azim=-62)
        ax.set_title(panel["model"], color=TEXT, fontsize=12, pad=2)
        panel["lines"] = []
        panel["ghosts"] = []
        panel["points"] = []
        for v, lang in enumerate(panel["langs"]):
            c = LANG_COLORS.get(lang, "#cccccc")
            line, = ax.plot([], [], [], color=c, lw=1.8)
            ghost, = ax.plot([], [], [], color=c, lw=0.7, alpha=0.25)
            point = ax.scatter([], [], [], s=55, color=c, depthshade=False)
            panel["lines"].append(line)
            panel["ghosts"].append(ghost)
            panel["points"].append(point)
        axes.append(ax)
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=LANG_COLORS[k], markersize=7, label=LANG_LABELS[k])
        for k in ["en", "es", "fr", "de"]
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, frameon=False, labelcolor=TEXT, fontsize=9, bbox_to_anchor=(0.5, 0.005))
    readout = fig.text(0.04, 0.055, "", color=TEXT, fontsize=9.5, family="monospace")

    def update(frame: int):
        artists = []
        parts = []
        for panel in panels:
            t = min(frame + 1, n_frames)
            for v in range(len(panel["langs"])):
                Q = panel["interp"][v, :t]
                panel["lines"][v].set_data(Q[:, 0], Q[:, 1])
                panel["lines"][v].set_3d_properties(Q[:, 2])
                panel["ghosts"][v].set_data(panel["interp"][v, t - 1 :, 0], panel["interp"][v, t - 1 :, 1])
                panel["ghosts"][v].set_3d_properties(panel["interp"][v, t - 1 :, 2])
                panel["points"][v]._offsets3d = ([Q[-1, 0]], [Q[-1, 1]], [Q[-1, 2]])
                artists.extend([panel["lines"][v], panel["ghosts"][v], panel["points"][v]])
            depth = panel["frames"][t - 1]
            row = panel["sim"].iloc[int(np.argmin(np.abs(panel["sim"].relative_depth - depth)))]
            parts.append(f"{panel['model']}: layer {int(row.layer):>2d}  mean cos {row.mean_pairwise_cos:+.3f}  min {row.min_pairwise_cos:+.3f}")
        readout.set_text("     |     ".join(parts))
        return artists + [readout]

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps, blit=False)
    out = ANIMATIONS_DIR / (out_name or f"crosslingual_{group_id}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = _ffmpeg_path()
    if ff:
        plt.rcParams["animation.ffmpeg_path"] = ff
    anim.save(str(out), writer=FFMpegWriter(fps=fps, bitrate=2600), savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    return out


def similarity_figure(model_keys: list[str], group_id: str = "translation_research") -> Path:
    apply_style()
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    colors = ["#7cc4ff", "#7ee0a3", "#e8a0bf", "#f2c66d"]
    for i, m in enumerate(model_keys):
        prof = similarity_profile(m, group_id)
        ax.plot(prof.relative_depth, prof.mean_pairwise_cos, color=colors[i % 4], label=f"{m} (mean)")
        ax.plot(prof.relative_depth, prof.min_pairwise_cos, color=colors[i % 4], ls="--", lw=1.0, alpha=0.8, label=f"{m} (min)")
    ax.set_xlabel("relative depth")
    ax.set_ylabel("pairwise cosine between languages (centered)")
    ax.set_title(f"Cross-lingual alignment through layers: {group_id.replace('_', ' ')}")
    ax.legend(fontsize=7.5, ncol=2, labelcolor=TEXT)
    out = FIGURES_DIR / f"crosslingual_{group_id}.svg"
    save(fig, out)
    return out

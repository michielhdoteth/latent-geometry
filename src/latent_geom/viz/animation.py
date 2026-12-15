"""MP4 animations of latent trajectories, including portrait reel format.

Every animation is driven by measured hidden states; the 3D view is a PCA
projection for display only, while the readout values (path length, turning
angle) are computed in the original representation space.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation

from ..config import ANIMATIONS_DIR
from ..metrics.geometry import path_metrics
from .projections import fit_pca
from .style import BG, GRID, MUTED, PANEL, TEXT, apply_style, domain_color


def _ffmpeg_path() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _trajectory_readouts(X: np.ndarray) -> list[dict]:
    """Cumulative readouts in the original space for each prefix length."""
    out = []
    for t in range(2, len(X) + 1):
        m = path_metrics(X[:t])
        out.append({"step": t - 1, "path": m["path_length"], "turn": m.get("angular_path_length", 0.0)})
    return out


def animate_sequence(
    X: np.ndarray,
    out_path: str | Path,
    title: str,
    subtitle: str = "",
    fps: int = 12,
    portrait: bool = False,
    color: str = "#7cc4ff",
) -> Path:
    """Animate one trajectory X (T, d) as a moving point with a growing trail."""
    apply_style()
    X = np.asarray(X, dtype=np.float64)
    proj = fit_pca(X, n_components=3)
    P = proj.transform(X)
    readouts = _trajectory_readouts(X)

    if portrait:
        fig = plt.figure(figsize=(10.8, 19.2), dpi=100)
        ax = fig.add_axes([0.06, 0.28, 0.88, 0.52], projection="3d")
        title_y, sub_y = 0.965, 0.935
        read_y = 0.14
    else:
        fig = plt.figure(figsize=(9.6, 6.4), dpi=110)
        ax = fig.add_axes([0.04, 0.08, 0.92, 0.78], projection="3d")
        title_y, sub_y = 0.955, 0.912
        read_y = 0.03

    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor(PANEL)
        axis.pane.set_edgecolor(GRID)
        axis._axinfo["grid"]["color"] = GRID
        axis._axinfo["grid"]["linewidth"] = 0.5
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.set_xlabel("PC1", color=MUTED, fontsize=8)
    ax.set_ylabel("PC2", color=MUTED, fontsize=8)
    ax.set_zlabel("PC3", color=MUTED, fontsize=8)

    pad = 0.08 * (P.max(axis=0) - P.min(axis=0) + 1e-9)
    ax.set_xlim(P[:, 0].min() - pad[0], P[:, 0].max() + pad[0])
    ax.set_ylim(P[:, 1].min() - pad[1], P[:, 1].max() + pad[1])
    ax.set_zlim(P[:, 2].min() - pad[2], P[:, 2].max() + pad[2])

    ev = proj.explained_variance_ratio
    fig.text(0.06, title_y, title, color=TEXT, fontsize=20 if portrait else 14, weight="medium")
    fig.text(
        0.06,
        sub_y,
        subtitle or f"PCA 3D view | explained variance {ev[0]*100:.0f}/{ev[1]*100:.0f}/{ev[2]*100:.0f}%",
        color=MUTED,
        fontsize=11 if portrait else 8.5,
    )
    readout = fig.text(0.06, read_y, "", color=TEXT, fontsize=13 if portrait else 9, family="monospace")

    trail, = ax.plot([], [], [], color=color, lw=1.6, alpha=0.95)
    ghost, = ax.plot([], [], [], color=color, lw=0.7, alpha=0.25)
    point = ax.scatter([P[0, 0]], [P[0, 1]], [P[0, 2]], s=90 if portrait else 40, color="#ffffff", depthshade=False)
    start = ax.scatter([P[0, 0]], [P[0, 1]], [P[0, 2]], s=40 if portrait else 20, color=MUTED, depthshade=False)

    def update(frame: int):
        t = frame + 1
        trail.set_data(P[:t, 0], P[:t, 1])
        trail.set_3d_properties(P[:t, 2])
        ghost.set_data(P[t - 1 :, 0], P[t - 1 :, 1])
        ghost.set_3d_properties(P[t - 1 :, 2])
        point.set_offsets(np.array([[P[t - 1, 0], P[t - 1, 1]]]))
        point.set_3d_properties(np.array([P[t - 1, 2]]), zdir="z")
        r = readouts[min(frame, len(readouts) - 1)] if readouts else {"step": 0, "path": 0, "turn": 0}
        readout.set_text(
            f"step {r['step']:>3d}   path {r['path']:8.3f}   turning {r['turn']:6.3f} rad"
        )
        ax.view_init(elev=22, azim=-60 + 30 * frame / max(len(P) - 1, 1))
        return trail, ghost, point, readout

    anim = FuncAnimation(fig, update, frames=len(P) - 1, interval=1000 / fps, blit=False)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = _ffmpeg_path()
    if ffmpeg:
        plt.rcParams["animation.ffmpeg_path"] = ffmpeg
    writer = FFMpegWriter(fps=fps, bitrate=2400 if portrait else 1800)
    anim.save(str(out_path), writer=writer, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    return out_path


def animate_domain_comparison(
    domain_hidden: dict[str, np.ndarray],
    out_path: str | Path,
    title: str,
    fps: int = 10,
    stride: int = 2,
) -> Path:
    """Animate one token-trajectory per domain on a shared PCA basis."""
    apply_style()
    names = sorted(domain_hidden)
    seqs = {k: np.asarray(v, dtype=np.float64)[::stride] for k, v in domain_hidden.items()}
    proj = fit_pca([v for v in seqs.values()], n_components=3)
    P = {k: proj.transform(v) for k, v in seqs.items()}
    T = min(len(v) for v in P.values())
    allp = np.concatenate([v[:T] for v in P.values()])
    pad = 0.08 * (allp.max(axis=0) - allp.min(axis=0) + 1e-9)

    fig = plt.figure(figsize=(9.6, 6.4), dpi=110)
    ax = fig.add_axes([0.03, 0.06, 0.72, 0.84], projection="3d")
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor(PANEL)
        axis.pane.set_edgecolor(GRID)
        axis._axinfo["grid"]["color"] = GRID
    ax.set_xlim(allp[:, 0].min() - pad[0], allp[:, 0].max() + pad[0])
    ax.set_ylim(allp[:, 1].min() - pad[1], allp[:, 1].max() + pad[1])
    ax.set_zlim(allp[:, 2].min() - pad[2], allp[:, 2].max() + pad[2])
    ax.tick_params(colors=MUTED, labelsize=7)
    fig.text(0.03, 0.955, title, color=TEXT, fontsize=14)
    ev = proj.explained_variance_ratio
    fig.text(0.03, 0.922, f"shared PCA basis | explained variance {ev[0]*100:.0f}/{ev[1]*100:.0f}/{ev[2]*100:.0f}%", color=MUTED, fontsize=8.5)

    lines, ghosts, points = {}, {}, {}
    for name in names:
        c = domain_color(name)
        lines[name], = ax.plot([], [], [], color=c, lw=1.5)
        ghosts[name], = ax.plot([], [], [], color=c, lw=0.6, alpha=0.2)
        points[name] = ax.scatter([], [], [], s=26, color=c, depthshade=False)
        fig.text(0.76, 0.85 - 0.05 * names.index(name), name, color=c, fontsize=9)

    def update(frame: int):
        t = frame + 1
        for name in names:
            Q = P[name][:t]
            lines[name].set_data(Q[:, 0], Q[:, 1])
            lines[name].set_3d_properties(Q[:, 2])
            ghosts[name].set_data(P[name][t - 1 :, 0], P[name][t - 1 :, 1])
            ghosts[name].set_3d_properties(P[name][t - 1 :, 2])
            points[name]._offsets3d = ([Q[-1, 0]], [Q[-1, 1]], [Q[-1, 2]])
        ax.view_init(elev=20, azim=-62 + 25 * frame / max(T - 1, 1))
        return list(lines.values()) + list(ghosts.values()) + list(points.values())

    anim = FuncAnimation(fig, update, frames=T - 1, interval=1000 / fps, blit=False)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = _ffmpeg_path()
    if ffmpeg:
        plt.rcParams["animation.ffmpeg_path"] = ffmpeg
    anim.save(str(out_path), writer=FFMpegWriter(fps=fps, bitrate=1800), savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    return out_path


def reel_from_sample(
    model_key: str,
    sample_id: str,
    layer: int,
    title: str,
    out_name: str | None = None,
    fps: int = 12,
) -> Path:
    """Portrait 1080x1920 reel from one stored activation."""
    from ..config import RAW_DIR

    p = RAW_DIR / model_key / "exploratory" / "activations" / f"{sample_id}.npz"
    with np.load(p, allow_pickle=True) as z:
        hidden = z["hidden"].astype(np.float32)
    X = hidden[layer]
    out = ANIMATIONS_DIR / (out_name or f"reel_{model_key}_{sample_id}_L{layer}.mp4")
    return animate_sequence(
        X,
        out,
        title=title,
        subtitle=f"{model_key} | layer {layer}/{hidden.shape[0]-1} | token trajectory",
        fps=fps,
        portrait=True,
        color=domain_color(sample_id.split("-")[0]),
    )

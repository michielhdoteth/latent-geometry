"""Interactive HTML exports (Plotly) driven by stored activations."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import ANIMATIONS_DIR, RAW_DIR
from .projections import fit_pca
from .style import DOMAIN_COLORS


def _rgb(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    return f"rgb({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)})"


def layer_slider_html(
    model_key: str,
    domains: list[str] | None = None,
    max_per_domain: int = 3,
    token_stride: int = 8,
    corpus_tag: str = "exploratory",
    out_name: str | None = None,
) -> Path:
    """2D PCA scatter with a layer slider; one shared basis across all layers.

    Points are individual token states. A shared basis keeps the axes stable
    while the slider moves through depth, so motion is meaningful.
    """
    import plotly.graph_objects as go

    act_dir = RAW_DIR / model_key / corpus_tag / "activations"
    by_domain: dict[str, list] = {}
    for p in sorted(act_dir.glob("*.npz")):
        domain = p.name.split("-")[0]
        if domains and domain not in domains:
            continue
        if len(by_domain.setdefault(domain, [])) >= max_per_domain:
            continue
        with np.load(p, allow_pickle=True) as z:
            hidden = z["hidden"].astype(np.float32)[:, ::token_stride, :]
            tokens = z["tokens"][::token_stride]
        by_domain[domain].append((hidden, tokens))

    if not by_domain:
        raise FileNotFoundError(f"no activations in {act_dir}")
    all_states = [h for v in by_domain.values() for h, _ in v]
    n_layers = min(h.shape[1] for h in all_states)
    proj = fit_pca([h.reshape(-1, h.shape[2]) for h in all_states], n_components=2)
    ev = proj.explained_variance_ratio

    frames = []
    for layer in range(n_layers):
        frame_data = []
        for domain in sorted(by_domain):
            hs = np.concatenate([h[layer] for h, _ in by_domain[domain]], axis=0)
            toks = [tok for h, t in by_domain[domain] for tok in t[: h[layer].shape[0]]]
            P = proj.transform(hs)
            frame_data.append(
                go.Scatter(
                    x=P[:, 0],
                    y=P[:, 1],
                    mode="markers",
                    marker=dict(size=4, color=_rgb(DOMAIN_COLORS.get(domain, "#cccccc")), opacity=0.55),
                    text=[str(t) for t in toks[: len(P)]],
                    name=domain,
                    showlegend=(layer == 0),
                )
            )
        frames.append(go.Frame(data=frame_data, name=str(layer)))

    fig = go.Figure(data=frames[0].data, frames=frames)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0a0c10",
        plot_bgcolor="#11151c",
        title=f"{model_key} | token states | shared PCA basis ({ev[0]*100:.1f}% + {ev[1]*100:.1f}%)",
        xaxis_title=f"PC1 ({ev[0]*100:.1f}%)",
        yaxis_title=f"PC2 ({ev[1]*100:.1f}%)",
        sliders=[
            dict(
                active=0,
                currentvalue=dict(prefix="layer "),
                steps=[dict(method="animate", args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True))], label=str(i)) for i in range(n_layers)],
            )
        ],
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.0,
                y=-0.18,
                buttons=[
                    dict(label="play", method="animate", args=[None, dict(frame=dict(duration=350, redraw=True), fromcurrent=True)]),
                    dict(label="pause", method="animate", args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))]),
                ],
            )
        ],
        margin=dict(l=60, r=30, t=70, b=80),
    )
    out = ANIMATIONS_DIR / (out_name or f"layers_{model_key}.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out), include_plotlyjs="cdn", full_html=True)
    return out


def layer_trajectory_3d_html(model_key: str, sample_ids: list[str], out_name: str | None = None) -> Path:
    """3D layer trajectories for a few tokens, colored by token index."""
    import plotly.graph_objects as go

    act_dir = RAW_DIR / model_key / "exploratory" / "activations"
    fig = go.Figure()
    for sid in sample_ids:
        p = act_dir / f"{sid}.npz"
        if not p.exists():
            continue
        with np.load(p, allow_pickle=True) as z:
            hidden = z["hidden"].astype(np.float32)
            tokens = z["tokens"]
        proj = fit_pca(hidden.transpose(1, 0, 2).reshape(-1, hidden.shape[2]), n_components=3)
        for t in range(0, hidden.shape[1], 8):
            X = proj.transform(hidden[:, t, :])
            fig.add_trace(
                go.Scatter3d(
                    x=X[:, 0], y=X[:, 1], z=X[:, 2],
                    mode="lines+markers",
                    marker=dict(size=2),
                    line=dict(width=2),
                    name=f"{sid} t{t} {tokens[t]}",
                    showlegend=False,
                    hovertemplate=f"{sid} token {t}: %{{text}}<extra></extra>",
                    text=[f"layer {i}" for i in range(len(X))],
                )
            )
    ev_note = "3D PCA per sample"
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0a0c10",
        plot_bgcolor="#11151c",
        title=f"{model_key} | layer trajectories (one line per token) | {ev_note}",
        scene=dict(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3"),
        margin=dict(l=0, r=0, t=60, b=0),
    )
    out = ANIMATIONS_DIR / (out_name or f"layer_trajectories_{model_key}.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out), include_plotlyjs="cdn", full_html=True)
    return out

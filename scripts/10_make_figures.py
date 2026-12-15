"""Generate all available figures and animations from stored results.

python scripts/10_make_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from latent_geom.config import ANIMATIONS_DIR, RAW_DIR  # noqa: E402
from latent_geom.viz.animation import animate_domain_comparison, animate_sequence  # noqa: E402
from latent_geom.viz.interactive import layer_slider_html  # noqa: E402
from latent_geom.viz.static import generate_all_available  # noqa: E402


def _load(model: str, corpus: str, sample_id: str) -> dict:
    p = RAW_DIR / model / corpus / "activations" / f"{sample_id}.npz"
    with np.load(p, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def domain_animation(model: str = "gpt2", layer: int = 6) -> Path:
    domains = ["poetry", "code", "mathematics", "conversation"]
    seqs = {}
    for d in domains:
        data = _load(model, "exploratory", f"{d}-000")
        seqs[d] = data["hidden"].astype(np.float32)[layer]
    return animate_domain_comparison(
        seqs,
        ANIMATIONS_DIR / f"domains_{model}_L{layer}.mp4",
        title=f"{model} | token trajectories at layer {layer} | four domains",
        fps=10,
        stride=2,
    )


def generation_reel(model: str = "gpt2", sample_id: str = "poetry-000") -> Path:
    p = RAW_DIR / model / "exploratory" / "generations" / f"{sample_id}.npz"
    with np.load(p, allow_pickle=True) as z:
        hidden = z["hidden"].astype(np.float32)
    layer = hidden.shape[0] // 2
    return animate_sequence(
        hidden[layer],
        ANIMATIONS_DIR / f"generation_reel_{model}_{sample_id}.mp4",
        title="Generation trajectory",
        subtitle=f"{model} | layer {layer}/{hidden.shape[0]-1} | autoregressive hidden states",
        fps=10,
        portrait=True,
        color="#7ee0a3",
    )


def perturbation_animation(model: str = "gpt2", sample_id: str = "technical-000", layer: int = 6) -> Path:
    base = np.load(RAW_DIR / model / "perturbation" / f"{sample_id}__base.npz", allow_pickle=True)["hidden"].astype(np.float32)
    shuf = np.load(RAW_DIR / model / "perturbation" / f"{sample_id}__token_shuffle.npz", allow_pickle=True)["hidden"].astype(np.float32)
    return animate_domain_comparison(
        {"base": base[layer], "token shuffle": shuf[layer]},
        ANIMATIONS_DIR / f"perturbation_{model}_{sample_id}.mp4",
        title=f"{model} | base vs token-shuffled | layer {layer}",
        fps=10,
        stride=2,
    )


def main() -> None:
    for p in generate_all_available():
        print("figure:", p)
    try:
        print("animation:", domain_animation())
    except Exception as exc:
        print("domain animation failed:", exc)
    try:
        print("animation:", generation_reel())
    except Exception as exc:
        print("generation reel failed:", exc)
    try:
        print("animation:", perturbation_animation())
    except Exception as exc:
        print("perturbation animation failed:", exc)
    try:
        print("html:", layer_slider_html("gpt2", domains=["poetry", "code", "mathematics", "conversation"]))
    except Exception as exc:
        print("interactive html failed:", exc)


if __name__ == "__main__":
    main()

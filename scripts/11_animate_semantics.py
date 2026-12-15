"""Animate one translated idea through the layers of several models.

Example:
python scripts/11_animate_semantics.py --group translation_research
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from latent_geom.viz.semantic_animation import animate_crosslingual, similarity_figure  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--group", default="translation_research")
    p.add_argument("--models", nargs="*", default=["gpt2", "qwen3.5-0.8b-base"])
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--frames", type=int, default=60)
    args = p.parse_args()
    print("figure:", similarity_figure(args.models, args.group))
    print("animation:", animate_crosslingual(args.models, args.group, fps=args.fps, n_frames=args.frames))


if __name__ == "__main__":
    main()

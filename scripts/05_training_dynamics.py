"""Experiment D: training dynamics on Pythia checkpoints.

python scripts/05_training_dynamics.py --steps 0 1000 4000 16000 143000 --n-per-domain 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from latent_geom.experiments.d_training import (  # noqa: E402
    analyze_training_dynamics,
    download_checkpoints,
    run_checkpoint_extractions,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="pythia-160m")
    p.add_argument("--steps", nargs="*", type=int, default=None)
    p.add_argument("--n-per-domain", type=int, default=4)
    p.add_argument("--corpus-tag", default="training")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--no-extract", action="store_true")
    p.add_argument("--no-analyze", action="store_true")
    args = p.parse_args()
    result = {}
    if not args.no_download:
        result["downloads"] = download_checkpoints(args.base, args.steps)
    if not args.no_extract:
        result["extractions"] = run_checkpoint_extractions(
            args.base, args.steps, n_per_domain=args.n_per_domain, corpus_tag=args.corpus_tag
        )
    if not args.no_analyze:
        result["analysis"] = analyze_training_dynamics(args.base, args.steps, corpus_tag=args.corpus_tag)
    print(json.dumps(result, indent=2, default=str)[:6000])


if __name__ == "__main__":
    main()

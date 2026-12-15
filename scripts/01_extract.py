"""Extract hidden-state trajectories and metrics for one model and corpus.

Examples
--------
python scripts/01_extract.py --model gpt2 --n-per-domain 25 --corpus-tag exploratory
python scripts/01_extract.py --model qwen3.5-0.8b-base --n-per-domain 25 --corpus-tag exploratory --generation
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from latent_geom.extraction import ExtractionConfig, run_extraction  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="registry key")
    p.add_argument("--corpus-tag", default="exploratory")
    p.add_argument("--n-per-domain", type=int, default=25)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--min-tokens", type=int, default=16)
    p.add_argument("--dtype", default=None, choices=[None, "float16", "bfloat16", "float32"])
    p.add_argument("--corpus-seed", type=int, default=0)
    p.add_argument("--generation", action="store_true")
    p.add_argument("--gen-samples-per-domain", type=int, default=5)
    p.add_argument("--gen-new-tokens", type=int, default=24)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--registry-key", default=None, help="registry entry to borrow when --model is a checkpoint label")
    p.add_argument("--revision", default=None, help="HF revision (branch/tag/commit) for checkpoint suites")
    args = p.parse_args()
    cfg = ExtractionConfig(
        model_key=args.model,
        corpus_tag=args.corpus_tag,
        n_per_domain=args.n_per_domain,
        max_tokens=args.max_tokens,
        min_tokens=args.min_tokens,
        dtype=args.dtype,
        corpus_seed=args.corpus_seed,
        generation=args.generation,
        gen_samples_per_domain=args.gen_samples_per_domain,
        gen_new_tokens=args.gen_new_tokens,
        limit=args.limit,
        overwrite=args.overwrite,
        registry_key=args.registry_key,
        revision=args.revision,
    )
    info = run_extraction(cfg)
    print(json.dumps({k: v for k, v in info.items() if k != "model"}, indent=2))


if __name__ == "__main__":
    main()

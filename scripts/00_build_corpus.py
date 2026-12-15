"""Build and record a corpus manifest (exploratory and main study)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from latent_geom.config import AGG_DIR, save_json  # noqa: E402
from latent_geom.data.domains import build_corpus, corpus_manifest  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-per-domain", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="exploratory")
    p.add_argument("--full", action="store_true", help="write every sample, not only the manifest")
    args = p.parse_args()
    samples = build_corpus(n_per_domain=args.n_per_domain, seed=args.seed)
    manifest = corpus_manifest(samples)
    out = AGG_DIR / "corpus" / f"{args.tag}_manifest.json"
    if not args.full:
        manifest = {k: v for k, v in manifest.items() if k != "samples"}
    save_json(out, manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()

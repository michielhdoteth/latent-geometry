"""Unified experiment runner.

Examples
--------
python scripts/run_experiment.py --experiment a --models gpt2
python scripts/run_experiment.py --experiment b --models gpt2 qwen3.5-0.8b-base
python scripts/run_experiment.py --experiment c --models gpt2 qwen3.5-0.8b-base
python scripts/run_experiment.py --experiment e --models gpt2
python scripts/run_experiment.py --experiment f --models gpt2
python scripts/run_experiment.py --experiment g --models gpt2
python scripts/run_experiment.py --experiment d --base pythia-160m --steps 0 1000 4000 16000 143000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from latent_geom.config import save_json  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True, choices=list("abcdefg"))
    p.add_argument("--models", nargs="*", default=[])
    p.add_argument("--corpus-tag", default="exploratory")
    p.add_argument("--n-perm", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--base", default="pythia-160m")
    p.add_argument("--steps", nargs="*", type=int, default=None)
    p.add_argument("--run-extractions", action="store_true", help="for D: download/extract checkpoints first")
    p.add_argument("--n-per-domain", type=int, default=4, help="for D checkpoint extraction")
    args = p.parse_args()
    exp = args.experiment

    if exp == "a":
        from latent_geom.experiments.a_domain import run_exp_a

        res = {m: run_exp_a(m, args.corpus_tag, n_perm=args.n_perm, seed=args.seed) for m in args.models}
    elif exp == "b":
        from latent_geom.experiments.b_layers import run_exp_b

        res = {m: run_exp_b(m, args.corpus_tag) for m in args.models}
    elif exp == "c":
        from latent_geom.experiments.c_crossgen import run_exp_c

        res = run_exp_c(args.models, args.corpus_tag, seed=args.seed)
    elif exp == "d":
        from latent_geom.experiments.d_training import analyze_training_dynamics, run_checkpoint_extractions

        res = {}
        if args.run_extractions:
            res["extractions"] = run_checkpoint_extractions(args.base, args.steps, n_per_domain=args.n_per_domain)
        res["analysis"] = analyze_training_dynamics(args.base, args.steps)
        res = json.loads(json.dumps(res, default=str))
    elif exp == "e":
        from latent_geom.experiments.e_semantic import run_exp_e

        res = {m: run_exp_e(m, seed=args.seed) for m in args.models}
    elif exp == "f":
        from latent_geom.experiments.f_perturbation import run_exp_f

        res = {m: run_exp_f(m, seed=args.seed) for m in args.models}
    elif exp == "g":
        from latent_geom.experiments.g_capability import (
            ablation_intervention,
            arithmetic_probe,
            geometry_loss_association,
        )

        res = {}
        for m in args.models:
            res[m] = {
                "association": geometry_loss_association(m, args.corpus_tag),
                "ablation": ablation_intervention(m, seed=args.seed),
                "arithmetic": arithmetic_probe(m, seed=args.seed),
            }
    else:  # pragma: no cover
        raise SystemExit(f"unknown experiment {exp}")
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()

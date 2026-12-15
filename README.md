# What Actually Happens Inside a Language Model?

**Latent geometry across language models, from GPT-2 to Qwen3.5**

An exploratory, reproducible study of how hidden-state geometry relates to
domain, meaning, training, and model behavior. The public repository contains
the analysis code, compact derived results, figures, and a detailed report.
The larger raw activation and per-sample extraction files are generated locally
and are intentionally excluded from the GitHub release; see
[`docs/results_index.md`](docs/results_index.md) for the evidence inventory.

> **Research status:** most cross-model findings are exploratory, based on 25
> generated samples per domain. A 200-sample-per-domain GPT-2 run now
> reproduces its layer-depth profile; the larger multi-model study remains
> incomplete. These results are not peer-reviewed or independently reproduced.

## Selected results

- Pythia-160M's curvature, path-length, and intrinsic-dimension depth-profile
  shapes are already highly correlated with the final checkpoint at random
  initialization. This is profile stability, not evidence that individual
  representations are unchanged.
- In Qwen3.5-0.8B, cosine similarity between four translations rises from
  0.41 at the embedding to 0.62 around layer 12, then falls to 0.17 at the
  output. This is an observed pattern; a shared semantic middle is one possible
  interpretation, not a demonstrated mechanism.
- Geometry classifies the study's eight text domains at 0.93–0.975 balanced
  accuracy, while TF-IDF reaches 1.00. The current corpus shows no demonstrated
  incremental domain-classification benefit from geometry.
- Removing the first principal direction raises GPT-2 loss by 1.63 nats in
  this intervention, while the Qwen3.5 effect is small and its interval
  includes zero. Functional importance does not transfer uniformly.

See the [full report](docs/research_report.md),
[experiment ledger](docs/experiment_ledger.md), and
[results index](docs/results_index.md) for methods, caveats, and artifact
locations.

![Cross-lingual translation similarity through model depth](figures/crosslingual_translation_research.png)

*Lines connect reported observations, not reconstructed intermediate
measurements. Independent model scales are used where figures compare models.*

## Evidence and release contents

The committed compact CSV/JSON tables and figures are derived from measured
activations. Local extraction manifests record model, corpus hash, precision,
and run metadata. Raw hidden-state arrays and per-sample parquet shards are
local outputs and are not included in this GitHub-ready branch because the
working raw outputs total about 10 GB. Re-run the documented pipeline to
regenerate them. No claim in this repository depends on the lost May 2025
measurements; those observations are described as motivation only.

Before citing a numeric result, consult its experiment's aggregate files and
the report's sample size, controls, inferential method, and stated limitations.

## Layout

```
configs/            model registry, corpus and experiment configuration
src/latent_geom/    library: adapters, data, metrics, experiments, visualization
scripts/            command-line entry points (numbered by pipeline stage)
tests/              unit tests for every metric and core utility
results/raw/        local raw activations and per-sample shards (not committed)
results/aggregated/ aggregated tables, statistics and JSON summaries
figures/            SVG/PNG scientific figures
animations/         MP4 and interactive HTML visualizations
docs/               literature review, methods, environment, report, ledger
```

## Setup

```
python -m pip install -r requirements.txt
```

Windows, Python 3.12, torch 2.12 (CUDA 12.6), transformers 5.19. See
`docs/environment.md` for the exact hardware and versions.

## Pipeline

```
python scripts/00_build_corpus.py --n-per-domain 25 --tag exploratory
python scripts/01_extract.py --model gpt2 --corpus-tag exploratory --generation
python scripts/run_experiment.py --experiment a --models gpt2
python scripts/run_experiment.py --experiment b --models gpt2
python scripts/run_experiment.py --experiment c --models gpt2 qwen3.5-0.8b-base
python scripts/run_experiment.py --experiment e --models gpt2
python scripts/run_experiment.py --experiment f --models gpt2
python scripts/run_experiment.py --experiment g --models gpt2
python scripts/05_training_dynamics.py --steps 0 1000 4000 16000 143000
python scripts/10_make_figures.py
python scripts/11_animate_semantics.py --group translation_research
```

Every stage is resumable: raw activations and per-sample metric shards are
verified and skipped when present. Models are loaded sequentially.

## Tests

```
$env:PYTHONPATH="src"; python -m pytest tests -q
```

## Documents

- `docs/literature_review.md`
- `docs/methods.md` (metric definitions, statistics, controls)
- `docs/research_report.md`
- `docs/experiment_ledger.md` (measured / hypothesis / interpretation / failure)
- `docs/environment.md`

## License and citation

Code is released under MIT. The original report, figures, animations, and
derived result tables are released under CC BY 4.0. Third-party and model
terms remain in force; see [LICENSING.md](LICENSING.md). Citation metadata is
in [CITATION.cff](CITATION.cff).

## GitHub release preparation

The `github-release` branch is the compact, upload-ready snapshot. It has a
clean history separate from the local working branch, excludes generated
activation caches, Python bytecode, and `.workspace` scratchpad content, and
retains the source code, analysis tables, figures, and methods. No remote is
configured in this checkout, so this preparation does not publish or push
anything.

To publish this branch after creating an empty GitHub repository, add its URL
as `origin` and run:

```
git push -u origin github-release:main
```


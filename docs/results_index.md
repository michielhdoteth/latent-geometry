# Results index

Generated artifacts, all produced by code in this repository from measured
activations. Sizes are approximate; SVG/PNG pairs are the same figure. The
GitHub-ready snapshot includes compact aggregate CSV/JSON evidence and figures;
large raw activation arrays and per-sample extraction shards remain local and
can be regenerated with the documented pipeline.

## Figures (`figures/`)

| File | What it shows |
|---|---|
| `pca_domains_<model>_L6.svg` | Shared-basis PCA of token states at layer 6, colored by domain (primary interpretable projection) |
| `umap_domains_gpt2_L6.svg` | Secondary exploratory UMAP projection, same data (distances approximate) |
| `profile_<model>_centered_effective_rank.svg` | Effective rank by relative depth and domain, with bootstrap 95% bands |
| `cka_<model>.svg` | Full inter-layer linear CKA matrix |
| `domain_separability.svg` | Domain silhouette of the metric space at each relative depth, per model |
| `curvature_heatmap_<model>.svg` | Domain x layer curvature, z-scored within domain |
| `displacement_heatmap_<model>.svg` | Domain x layer mean step displacement |
| `exp_a_<model>.svg` | Domain classification accuracy per feature set vs permutation null |
| `perturbation_<model>.svg` | Mean geometric change under each perturbation |
| `ablation_<model>.svg` | Loss increase from ablating PC1, PC2 or random directions |
| `semantic_alignment.svg` | Within-group cosine effect by equivalence type and model |
| `crossgen_centered_effective_rank.svg` | Cross-generational effective-rank profile on the relative-depth grid |
| `crosslingual_translation_research.svg` | Mean and minimum pairwise cosine between four translations through depth |
| `training_dynamics_pythia-160m_centered_effective_rank.svg` | Effective-rank depth profile at each Pythia checkpoint |

## Animations (`animations/`)

| File | What it shows |
|---|---|
| `crosslingual_translation_research.mp4` | One idea in English/Spanish/French/German moving through every layer of GPT-2 and Qwen3.5 (separate PCA bases per model; measured cosine readout) |
| `domains_gpt2_L6.mp4` | Four domain token trajectories at layer 6 on a shared basis |
| `perturbation_gpt2_technical-000.mp4` | Base vs token-shuffled trajectory of one sample |
| `generation_reel_gpt2_poetry-000.mp4` | Portrait 1080x1920 reel of a generation trajectory |
| `reel_gpt2_poetry-000_L6.mp4` | Portrait 1080x1920 reel of a token trajectory |
| `layers_gpt2.html` | Interactive Plotly layer slider (shared PCA basis across layers) |

## Tables (`results/`)

| Path | Contents |
|---|---|
| `results/raw/<model>/<corpus>/activations/*.npz` | Local, regenerable raw hidden states (float16), token ids, offsets, loss; excluded from GitHub snapshot |
| `results/raw/<model>/<corpus>/metrics/*.parquet` | Local, regenerable per-sample metric shards; excluded from GitHub snapshot |
| `results/raw/<model>/<corpus>/*.parquet` | Local assembled sample-level tables; excluded from GitHub snapshot |
| `results/raw/<model>/<corpus>/manifest.json` | Local run provenance: model, dtype, device, counts, timings, precision check, corpus hash |
| `results/aggregated/exp_a/*.json` | Domain-classification scores, nulls, p and q values, paired gains |
| `results/aggregated/exp_b/<model>/` | Domain layer profiles, CKA matrix, separability, reorganization |
| `results/aggregated/exp_b/gpt2_main/` | GPT-2 200-samples-per-domain layer-profile replication |
| `results/aggregated/exp_c/` | Cross-model profiles, pairwise tests, Mantel tests, matched-token CKA |
| `results/aggregated/exp_d/` | Checkpoint profiles and convergence summary |
| `results/aggregated/exp_e/` | Semantic-preservation pair tables and summaries |
| `results/aggregated/exp_g/` | Geometry-loss associations, ablation, arithmetic probe |
| `results/aggregated/exp_instruction/` | Qwen2.5 base/instruct hidden-state alignment and loss comparison |
| `results/aggregated/precision/` | float16 vs float32 sensitivity check |

## Evidence boundary

The public aggregate outputs support inspection of the reported summaries and
many pairwise observations. They do not let a reader independently recompute
every statistic from raw hidden states because those large arrays and
per-sample tables are not included. The scripts and local manifests document
how to regenerate those files. Results described as exploratory remain
exploratory. The GPT-2 depth-profile replication has 200 samples per domain;
the broader multi-model 200-sample study is not complete.

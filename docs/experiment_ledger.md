# Experiment ledger

Legend: MEASURED = produced by code in this repository and stored under
`results/`; HYPOTHESIS = stated before or after seeing data but not yet
tested; INTERPRETATION = a reading of measured results; FAILURE = a method or
run that did not work and what replaced it.

## Infrastructure

| ID | Item | Status | Evidence |
|---|---|---|---|
| I1 | Model registry verified against HF Hub (13 checkpoints) | MEASURED | `configs/models.yaml` |
| I2 | Architecture-independent hidden-state adapter | MEASURED | `src/latent_geom/models/adapter.py`; GPT-2 and Qwen3.5-0.8B smoke tests |
| I3 | Metric suite with analytic unit tests | MEASURED | `tests/test_metrics.py`, 18 passed |
| I4 | Balanced 10-domain corpus generator with hashes | MEASURED | `src/latent_geom/data/domains.py`; 250 samples, all unique, >=64 tokens |
| I5 | Resumable extraction storing raw activations separately | MEASURED | `results/raw/*/manifest.json` |
| I6 | TwoNN slope estimator on synthetic data | FAILURE | Biased upward (d=10 -> ~13.5); replaced by the exact MLE (d=10 -> ~9.4-10) |
| I7 | Qwen4-0.8B checkpoint | FAILURE | Does not exist on the Hub as of 2026-12-14; not registered |
| I8 | float16 vs float32 precision check (GPT-2) | MEASURED | Hidden relative error 0.00067 mean / 0.0028 max; metric-vector relative error 0.00081 mean / 0.0031 max; cosine >= 0.9999999 |
| I9 | Metric-shard resume | MEASURED | Second run of a completed extraction: 3.4 s vs 66 s, identical row counts |
| I10 | Instruction-tuning matched pair (Qwen2.5-0.5B base/instruct) | MEASURED | Same tokenizer so tokens align exactly; per-layer CKA 0.9989 mean, 0.984 min at layer 24; loss on raw text +0.134 nats for instruct |

## Experiments

| ID | Experiment | Models | Status | Headline |
|---|---|---|---|---|
| A | Domain geometry vs lexical/surface baselines | GPT-2, Pythia-160M, Qwen3-0.6B, Qwen3.5-0.8B | MEASURED | Geometry predicts domain at 0.93-0.975 balanced accuracy (chance 0.125), but adds nothing significant over TF-IDF lexical features in any model (paired permutation p = 0.37-0.90 over surface, p = 0.73-0.90 over lexical) |
| B | Layer evolution, CKA, separability | Same four models | MEASURED | GPT-2: separability peaks at layer 4 and collapses by layer 9; Pythia, Qwen3 and Qwen3.5 peak at their final layers. Largest adjacent CKA drops: GPT-2 0.283 (11->12), Pythia 0.311 (11->12), Qwen3 0.315 (27->28), Qwen3.5 0.422 (15->16) |
| C | Cross-generational comparison | All pairs of the four models | MEASURED | Domain-rank Spearman 0.33-0.74 (highest within the Qwen lineage); Mantel r from -0.04 (GPT-2/Qwen3.5, p=0.52) to +0.67 (GPT-2/Qwen3, p=0.001); no domain-metric difference survives BH for GPT-2/Qwen3.5 |
| D | Training dynamics on Pythia checkpoints | Pythia-160M steps 0/1k/4k/16k/143k | MEASURED | Curvature, path-length and TwoNN depth profiles are already fixed at initialization (corr 0.95-1.0 with final); anisotropy develops monotonically (0.28 -> 0.86 by 16k); effective rank has a step-1k transient (corr -0.26) then converges by 16k |
| E | Semantic preservation (format/paraphrase/translation) | GPT-2, Pythia-160M, Qwen3-0.6B, Qwen3.5-0.8B | MEASURED | Paraphrase aligns in GPT-2 (+0.27), Pythia (+0.45) and Qwen3.5 (+0.98) but not Qwen3 (-0.08, n.s.); translation anti-aligns in GPT-2 (-0.17) and Pythia (-0.10), is null in Qwen3 (+0.03), and aligns strongly in multilingual Qwen3.5 (+0.87); format aligns only in Qwen3 (+0.10) and Qwen3.5 (+0.25) |
| F | Perturbation and recovery | GPT-2, Qwen3.5-0.8B | MEASURED | Order-destroying shuffles give the largest loss increases (+3.3 to +4.5 nats) and raise intrinsic dimension; effective-rank response has opposite signs across models (GPT-2 -0.02, Qwen3.5 +1.3) |
| G | Geometry and capabilities | GPT-2, Qwen3.5-0.8B | MEASURED | 58/81 and 66/80 geometry features correlate with loss at q<0.05. Ablating PC1 raises GPT-2 loss by 1.63 nats [0.78, 2.37] vs 0.019 for random directions; in Qwen3.5 PC1 (+0.035) beats random (+0.0003) but not PC2 (+0.045) |
| H | Main study, 200 per domain | GPT-2, Qwen3.5-0.8B | PARTIAL | GPT-2 complete (2000 samples, 26,000 token-layer records): Experiment B replicates the exploratory profile exactly (peak layer 4; min adjacent CKA 0.283 at 11->12; mean 0.909). Main-study A and Qwen3.5 main extraction running |
| I | Instruction tuning matched pair | Qwen2.5-0.5B vs Instruct | MEASURED | Per-layer CKA 0.9989 mean, 0.984 min at the final layer; loss on raw text +0.134 nats for Instruct; silhouette peak at layer 4 in both. Instruction tuning leaves plain-text token geometry almost unchanged |

## Hypotheses

| ID | Hypothesis | Basis |
|---|---|---|
| H1 | Domain information is present in trajectory shape but is largely redundant with lexical/format statistics | A |
| H2 | Domain separability peaks in the middle of the network and is reorganized by late layers | B on GPT-2 only |
| H3 | Semantic alignment across surface forms increases with model generation and multilingual training | E; confounded by scale, data and tokenizer |
| H4 | Mid-network cross-lingual convergence followed by final-layer divergence is a property of modern multilingual models | Cross-lingual profiles (Qwen3.5 mean cosine 0.41 -> 0.62 at layer 12 -> 0.17 final; GPT-2 flat near 0.05) |
| H5 | The top principal direction of the residual stream is functionally special, unlike random directions | G ablation on GPT-2 |
| H6 | Geometric structure emerges early in pretraining and then refines | D, to be tested |
| H7 | Token-shuffling reduces path length because order-dependent smoothness is destroyed, while raising intrinsic dimension and loss | F on GPT-2 |

## Interpretations

| ID | Interpretation | Evidence | Confidence |
|---|---|---|---|
| N1 | The domain signature is mostly a surface/lexical signature in these small models | A, all models | Medium; synthetic corpus may inflate surface separability |
| N2 | GPT-2 compresses domain distinctions in its final layer, while Qwen3.5 expands them | B profiles | Medium; different normalization and architectures |
| N3 | Meaning-level alignment across languages and formats is not present in GPT-2 but is present in Qwen3.5 | E | Medium; one model per generation, many confounds |
| N4 | Cross-lingual representations converge mid-network and diverge at the output in Qwen3.5 | Mean-pooled centered cosine profiles | Medium; mean pooling over different token counts |
| N5 | Not all "progress" is monotone: domain-rank agreement between generations is only moderate | C | Low-medium; n=8 domains limits the Mantel test |

## Failures and negative findings

- TwoNN EDF slope fit rejected after analytic validation (I6).
- Qwen4 does not exist on the Hub (I7).
- Experiment A: geometry does not improve domain prediction over lexical features in either primary model (negative).
- Experiment C: no individual domain-metric difference survives BH correction; the Mantel test on domain geometry distances is not significant (negative).
- The interactive layer slider and the animation pipeline required dtype and indexing fixes (documented in git-history-like edits; final code passes).

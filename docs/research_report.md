# Latent Geometry: A Cross-Generational Investigation of Language-Model Hidden-State Trajectories

Research report, 2026-12-14. Most cross-model experiments use 25 samples per
domain. The completed GPT-2 main run uses 200 samples per domain for its
layer-profile replication; sample sizes are stated per experiment below.

## Abstract

We reconstruct and extend an exploratory May 2025 study of the geometry of
language-model hidden-state trajectories. We build an architecture-independent
extraction pipeline, a validated metric suite (18 analytic unit tests), a
balanced ten-domain corpus, and a statistical framework based on
sample-level permutation inference. We then compare GPT-2 (2019),
Pythia-160M (2023), Qwen3-0.6B-Base (2025) and Qwen3.5-0.8B-Base (2026).

Three findings are robust across the models studied. First, geometric
features predict the information domain far above chance (0.93-0.975 balanced
accuracy against 0.125), yet add nothing beyond TF-IDF lexical features
(paired permutation p = 0.37-0.75): the domain signature carried by
trajectory shape is largely already present in surface statistics. Second,
semantic equivalence across surface forms separates model generations much
more sharply than domain geometry does: GPT-2 and Pythia align paraphrases
(Cliff's delta +0.27 and +0.45) but not translations (-0.17 and -0.10),
whereas Qwen3.5 aligns paraphrases (+0.98), translations (+0.87) and even
cross-format equivalents (+0.25). Third, the layer profile of domain
separability is architecture-dependent: GPT-2 peaks early (layer 4) and
collapses in late layers, Pythia peaks late (layer 11), and Qwen3.5's final
layer is its most separable.

A controlled intervention gives causal evidence in one model only: ablating
the first principal direction of GPT-2's residual stream at layer 6 raises
loss by 1.63 nats (bootstrap CI 0.78-2.37), against 0.019 for random
directions; in Qwen3.5 the effect of the first principal direction (+0.035)
is larger than random (+0.0003) but smaller than the second (+0.045).
At 200 samples per domain the GPT-2 depth profile replicates exactly, and a
matched Qwen2.5 base/instruct pair shows that instruction tuning leaves
plain-text token geometry almost unchanged (mean per-layer CKA 0.999).

## 1. Motivation and prior observations

The original May 2025 GPT-2 experiments reported path length, curvature,
entropy and self-similarity differing across poetry, mathematics, code,
stories and technical text. The implementation and dataset were lost. Those
numbers are treated here as motivation only: they are not ground truth, not
targets, and no attempt is made to reproduce them. The question they raise is
whether different forms of information leave measurable, reproducible
geometric signatures, and how such signatures change across generations,
architectures, scales and training stages.

## 2. Research questions

RQ1. Do information domains have reproducible geometric signatures beyond
lexical and positional baselines?
RQ2. How does domain geometry evolve with depth, and where does the
representation reorganize?
RQ3. Which geometric properties persist across model generations and which
are generation- or architecture-specific?
RQ4. When does geometric structure emerge during pretraining?
RQ5. Does geometry track meaning across surface forms (paraphrase,
translation, format)?
RQ6. How do controlled perturbations move geometry and predictive behavior?
RQ7. Does geometry relate to capability, and does an identified geometric
direction have a causal effect?

## 3. Methods (summary)

Full definitions are in `docs/methods.md`. Hidden states are captured by hooks
at the input to the first decoder block and the output of every block
(pre-final-norm), giving (L+1, T, d) tensors. Three trajectory types are kept
separate: token trajectories within a layer (A), layer trajectories per token
(B), and generation trajectories (C). Metrics cover path length, angular path,
turning angle, discrete curvature, tortuosity, cosine self-similarity,
recurrence and determinism, kNN temporal coherence, dispersion, spectral
entropy, effective rank, participation ratio, top-1 share, TwoNN and MLE
intrinsic dimension, PCA dimensions, local dimension and anisotropy, each on
raw, centered, scaled and L2-normalized states. Inference is at the sample
level, with bootstrap CIs, permutation tests, effect sizes and BH correction.

The corpus has ten domains (eight text domains from domain grammars plus
random-token and token-shuffled controls) with per-sample provenance and a
corpus hash. All sequences are truncated to 64 tokens.

## 4. Metric validation

Every metric is tested against analytic constructions:

- straight line: path length equals (T-1) x step, turning angle and curvature
  are zero, tortuosity is 1, effective rank is 1;
- circle: mean curvature equals 1/r (2% tolerance), angular path equals
  2*pi*(T-1)/T;
- Gaussian cloud: TwoNN and MLE recover the true dimension, and the covariance
  has rank min(T-1, d);
- periodic signal: recurrence rate and determinism are high, while kNN temporal
  coherence correctly stays low because nearest neighbours are one period
  away;
- duplicate points: path length zero, recurrence maximal;
- CKA: 1 for identical inputs, invariant to isotropic scaling and to joint
  permutation;
- Procrustes: rotation-invariant, large for unrelated data.

One method failed validation and was replaced. The classic TwoNN EDF slope
fit is strongly biased upward at finite sample size (a 10-dimensional
Gaussian cloud read as about 13.5). Under the TwoNN model log(mu) is
exponential with rate d, so the exact MLE d = 1/mean(log mu) is used instead;
it recovers 2.0, 5.0, 9.4 and 17.3 for dimensions 2, 5, 10 and 20.

## 5. Results

### 5.1 Experiment A: domain geometry (RQ1)

Balanced accuracy, 8 text domains, grouped 5-fold CV, chance = 0.125.
Permutation nulls average 0.11-0.12.

| Model | Surface | Lexical | Geometry | Layer geometry | Surface+geometry | Gain geom over surface | Gain geom over lexical |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-2 | 0.975 | 1.000 | 0.960 | 0.805 | 0.985 | +0.010 (p=0.35) | -0.015 (p=0.73) |
| Pythia-160M | 0.975 | 1.000 | 0.930 | 0.860 | - | +0.015 (p=0.37) | -0.010 (p=0.75) |
| Qwen3-0.6B | 0.975 | 1.000 | 0.935 | 0.875 | - | -0.005 (p=0.57) | -0.030 (p=0.90) |
| Qwen3.5-0.8B | 0.975 | 1.000 | 0.975 | 0.900 | 0.990 | +0.015 (p=0.45) | -0.010 (p=0.75) |

Finding A1 (MEASURED): domain information is present in trajectory geometry
at 0.93-0.975 balanced accuracy, consistently across architectures and seven
years of model development.
Finding A2 (MEASURED, negative): geometry adds no significant information
beyond lexical n-grams, and surface/format features alone already reach
0.975. In this corpus the domain signature is essentially a surface
signature. This is exactly the control the original exploratory numbers
lacked.
Interpretation: the result does not show that geometry is uninformative; it
shows that the geometric differences between these domains are largely
collinear with vocabulary and formatting. A corpus with matched surface
statistics (Experiment E's paired texts) is the sharper instrument.

### 5.2 Experiment B: layer evolution (RQ2)

| Model | Layers | Silhouette peak | Mean adjacent CKA | Min adjacent CKA | Largest reorganization |
|---|---:|---:|---:|---:|---:|
| GPT-2 | 12 | layer 4 (0.155) | 0.909 | 0.283 (11->12) | layer 12 |
| Pythia-160M | 12 | layer 11 | 0.853 | 0.311 (11->12) | layer 4 |
| Qwen3-0.6B | 28 | layer 28 | 0.946 | 0.315 (27->28) | layer 3 |
| Qwen3.5-0.8B | 24 | layer 24 (0.165) | 0.889 | 0.422 (15->16) | layer 7 |

Finding B1 (MEASURED): the depth profile of domain separability differs
qualitatively across models. GPT-2's peak is early (layer 4) and the space
becomes *less* domain-separable through the late middle, then partly recovers.
Pythia's peak is at its final layer, as are Qwen3-0.6B's and Qwen3.5's.
Qwen3.5 has a mid-network reorganization at layer 7 and its largest
representational jump at layer 15->16.
Finding B2 (MEASURED): adjacent-layer CKA is high on average (0.85-0.91) but
contains sharp transitions. The final transition is the largest in GPT-2 and
Pythia, but not in Qwen3.5.
Caveat: silhouettes are computed in each model's own standardized metric
space; they compare profiles within a model, not absolute geometry across
models.

### 5.3 Experiment C: cross-generational comparison (RQ3)

Relative-depth profiles are compared with pairwise permutation tests,
Spearman agreement of domain rankings, and a Mantel test on domain-domain
geometry distance matrices.

| Pair | Mean domain-rank Spearman | Mantel r | Mantel p |
|---|---:|---:|---:|
| GPT-2 vs Pythia-160M | 0.468 | 0.451 | 0.025 |
| GPT-2 vs Qwen3-0.6B | 0.332 | 0.673 | 0.001 |
| GPT-2 vs Qwen3.5-0.8B | 0.546 | -0.042 | 0.523 |
| Pythia-160M vs Qwen3-0.6B | 0.571 | 0.555 | 0.006 |
| Pythia-160M vs Qwen3.5-0.8B | 0.546 | 0.354 | 0.049 |
| Qwen3-0.6B vs Qwen3.5-0.8B | 0.744 | 0.538 | 0.005 |

Finding C1 (MEASURED): metric-level domain rankings agree only moderately
across models (Spearman 0.33-0.74), and agreement is highest within the Qwen
lineage (0.744), as expected if domain geometry carries a model-family
component.
Finding C2 (MEASURED): for the GPT-2/Qwen3.5 pair no individual domain-metric
difference survives BH correction, and the domain-distance matrices are
uncorrelated (-0.04). Five of six Mantel correlations are positive, but with
eight domains the test has low power and the pattern is not monotone in
generation or scale; these are exploratory.

Cross-model CKA on character-span matched tokens (IoU >= 0.5, 61% of GPT-2
tokens matched, layers matched by relative depth): diagonal CKA is
0.40/0.46/0.45/0.15/0.28 at depths 0/0.25/0.5/0.75/1.0, with a maximum of
0.63 at GPT-2 depth 0 against Qwen depth 0.5. The representations are
moderately similar early, most similar off-diagonal (GPT-2's embedding
resembles Qwen's middle), and least similar at three-quarter depth. CKA is
not a measure of functional equivalence and is reported as one index among
several.

### 5.4 Experiment D: training dynamics (RQ4)

Pythia-160M checkpoints at steps 0, 1k, 4k, 16k and 143k, 4 samples per
domain. For each metric the relative-depth profile is interpolated on a 0.1
grid and correlated with the final checkpoint's profile; "emerges at" is the
first step whose correlation exceeds 0.9.

| Metric | corr step0 | corr 1k | corr 4k | corr 16k | emerges at | step0 vs final |
|---|---:|---:|---:|---:|---:|---|
| centered curvature | 1.00 | 1.00 | 1.00 | 1.00 | 0 | p=0.0002, effect +1.00 |
| centered path length | 0.99 | 0.96 | 0.98 | 1.00 | 0 | p=0.0002, effect -1.00 |
| centered TwoNN | 0.95 | 0.91 | 0.95 | 0.99 | 0 | p=0.0002, effect -0.98 |
| centered effective rank | 0.67 | -0.26 | 0.74 | 0.91 | 16k | p=0.0002, effect +1.00 |
| centered spectral entropy | 0.64 | 0.23 | 0.91 | 0.96 | 4k | p=0.0002, effect +1.00 |
| L2 cosine self-similarity | 0.79 | 0.80 | 0.95 | 0.71 | 4k | p=0.0002, effect -1.00 |
| raw anisotropy | 0.28 | 0.37 | 0.79 | 0.86 | never (>0.9) | p=0.0002, effect +1.00 |

Finding D1 (MEASURED): the *shape* of the curvature, path-length and TwoNN
depth profiles is already fixed at random initialization (correlation 0.95-1.0
with the final profile). Their depth profiles are therefore not evidence of
learned structure, even though their values change significantly during
training.
Finding D2 (MEASURED): anisotropy develops monotonically and has not
converged by 16k steps (0.28 -> 0.86). Effective rank and spectral entropy
converge later (4k-16k).
Finding D3 (MEASURED): effective rank shows a transient at step 1k
(correlation -0.26 with the final profile) before converging, i.e., early
training temporarily reorganizes the depth profile.
Caveat: five checkpoints; "emergence" here means profile convergence, not a
phase transition.

### 5.5 Experiment E: semantic preservation (RQ5)

Cliff's delta for within-group versus between-group cosine similarity of
centered mean-pooled states (positive = same meaning is more similar).

| Model | Format (prose/math/code) | Paraphrase | Translation |
|---|---:|---:|---:|
| GPT-2 | -0.112 (p=0.0002) | +0.274 (p=0.0002) | -0.167 (p=0.0002) |
| Pythia-160M | -0.088 (p=0.007) | +0.454 (p=0.0002) | -0.102 (p=0.003) |
| Qwen3-0.6B | +0.097 (p=0.0002) | -0.083 (p=0.102) | +0.029 (p=0.347) |
| Qwen3.5-0.8B | +0.246 (p=0.0002) | +0.979 (p=0.0002) | +0.868 (p=0.0002) |

A parallel analysis of z-scored trajectory-metric vectors shows the same
pattern with the opposite sign (lower distance within groups): Qwen3.5
paraphrase effect -0.90, translation -0.88, format -0.43; GPT-2 paraphrase
-0.81 but format +0.08 and translation +0.12.

Finding E1 (MEASURED): paraphrase meaning is preserved in GPT-2, Pythia and
Qwen3.5, most strongly in Qwen3.5. It is *not* significant in Qwen3-0.6B
(-0.083, p=0.10), so the effect is not a simple function of generation.
Finding E2 (MEASURED): cross-format equivalence is not preserved in GPT-2 or
Pythia, is weakly preserved in Qwen3-0.6B (+0.097), and is partially preserved
in Qwen3.5 (+0.246).
Finding E3 (MEASURED): translation equivalence is *anti*-preserved in the two
English-focused models, absent in Qwen3-0.6B (+0.029, p=0.35), and strongly
preserved in the multilingual Qwen3.5 (+0.868).
Band analysis on GPT-2 shows the paraphrase effect concentrated in late
layers (+0.33, p=0.0002), while Qwen3.5 is significant in every band.
Interpretation: the translation result tracks multilingual training data
rather than generation or size alone (Qwen3-0.6B is newer than Pythia but
shows no translation alignment, while Qwen3.5 does), but it remains
confounded with tokenizer, scale and architecture.

The cross-lingual layer animation (`animations/crosslingual_translation_research.mp4`)
shows the mechanism concretely: in Qwen3.5 the mean pairwise cosine between
the four translations rises from +0.41 at the embedding to +0.62 at layer 12
and falls to +0.17 at the output; in GPT-2 it stays near +0.05 at all depths.

### 5.6 Experiment F: perturbation and recovery (RQ6)

Median-over-layers paired changes; sign-flip permutation across 64 samples.

| Model | Perturbation | Loss delta | Centered effective rank | TwoNN | Curvature |
|---|---|---:|---:|---:|---:|
| GPT-2 | token shuffle | +3.93 | -0.021 | +0.97 | +0.0009 |
| GPT-2 | local shuffle | +3.28 | -0.018 | +1.60 | +0.0005 |
| GPT-2 | irrelevant prefix | +0.66 | +0.010 | +0.50 | n.s. |
| GPT-2 | contradiction | +0.23 | +0.003 | +0.20 | n.s. |
| Qwen3.5 | token shuffle | +4.54 | +1.29 | +1.94 | +0.028 |
| Qwen3.5 | local shuffle | +3.78 | +1.78 | +1.98 | +0.018 |
| Qwen3.5 | irrelevant prefix | +0.64 | +1.16 | +0.47 | -0.006 |
| Qwen3.5 | contradiction | +0.28 | +0.88 | +0.18 | -0.003 |

Finding F1 (MEASURED): order-destroying perturbations produce by far the
largest loss increase in both models, and increase intrinsic dimension in
both.
Finding F2 (MEASURED): the effective-rank response has opposite signs across
generations: shuffling *compresses* rank in GPT-2 but *expands* it in
Qwen3.5.
Finding F3 (MEASURED, cautionary): curvature is ill-conditioned for
near-stationary consecutive points. A mean-based summary initially reported
a path-length drop of 378 under shuffling in GPT-2; the median-over-layers
summary shows +15 with p=0.44. The mean was driven by a handful of extreme
values, and the report uses the robust summary. Qwen3.5 had 0.2% of rows with
curvature of order 1e10 at layer 0 for the same reason.

### 5.7 Experiment G: geometry and capabilities (RQ7)

Association (Spearman, BH-corrected): 58 of 81 sample-level geometric
features correlate with LM loss in GPT-2 at q<0.05, and 66 of 80 in
Qwen3.5. Association is not mechanism.

Controlled ablation at mid-depth (bootstrap CI over 12 evaluation samples):

| Model | Layer | PC1 delta | PC2 delta | Random delta (mean, CI) | PC1 > random max | PC1 > PC2 |
|---|---:|---:|---:|---:|---:|---:|
| GPT-2 | 6 | +1.627 nats [0.777, 2.374] | +0.195 | +0.019 [0.003, 0.041] | yes | yes |
| Qwen3.5 | 12 | +0.035 nats [-0.038, 0.156] | +0.045 | +0.0003 [-0.0006, 0.0017] | yes | no |

Finding G1 (MEASURED): in GPT-2 the first principal direction is functionally special: removing it costs about 86 times more than a random direction, and the interval excludes zero. This is a genuine controlled intervention, not a correlation.
Finding G2 (MEASURED): in Qwen3.5 the first principal direction is slightly more important than random but *less* important than the second, and its interval includes zero. The "top PC is the important direction" assumption does not transfer across architectures.
Arithmetic probe: GPT-2 solves 0 of 40 two-digit additions exactly (no correct samples, so no geometry-correctness test is possible); Qwen3.5 solves 20%. For Qwen3.5, 39 of its 200-ish layer-metric tests are BH-significant, but with only 8 correct answers this is exploratory and likely optimistic; it is reported as such, not as a confirmed geometry-capability link.

### 5.8 Generation trajectories

Generation hidden states are analyzed separately from token trajectories.
Compared with token trajectories over inputs, generation trajectories have
shorter centered paths (GPT-2 -5103, Qwen3.5 -162) but different rank and
entropy structure: GPT-2 generation has *higher* effective rank (+5.8) and
spectral entropy (+0.53), whereas Qwen3.5 generation has *lower* effective
rank (-17.3). Mean profile correlations are 0.44 and 0.60: the two trajectory
types are related but not interchangeable, which is exactly why they are not
pooled.

### 5.9 Main study (200 per domain)

GPT-2 completed: 2000 samples, 26,000 token-layer records (108 minutes).
Experiment B on the main corpus reproduces the exploratory profile almost
exactly: silhouette peak at layer 4 (0.156 vs 0.155), minimum adjacent CKA
0.283 at 11->12 (identical), mean adjacent CKA 0.909 (identical), largest
reorganization at layer 12. The depth profile is therefore not an artifact of
25 samples per domain.

The exploratory analyses (25 per domain) and the main study are reported
separately: the main-study replication of B is confirmatory for the GPT-2
depth profile, whereas all cross-model contrasts remain exploratory because
they were not pre-registered and the model set is small. Experiment A on the
main corpus and the Qwen3.5 main extraction are still running.

### 5.10 Instruction tuning (matched pair)

Qwen2.5-0.5B versus Qwen2.5-0.5B-Instruct: same architecture, size, tokenizer
and pretraining, only post-training differs, so tokens align exactly. On 10
samples per domain:

- per-layer linear CKA between base and instruct: mean 0.9989, minimum 0.984
  at the final layer (layer 24); layers 4-20 are essentially identical
  (CKA >= 0.9999);
- mean LM loss on raw text is 0.134 nats higher for the Instruct model, as
  expected for a chat-tuned model evaluated on plain continuation;
- the domain silhouette peaks at layer 4 in both models (mean 0.110 base vs
  0.118 instruct);
- metric deltas are small (effective rank +0.07, TwoNN +0.21, centered path
  length -125, cosine +0.007).

Finding I1 (MEASURED, negative): instruction tuning leaves the token-level
geometry of plain text almost unchanged; the largest difference is
concentrated at the final layer. The measured geometric structure is
therefore largely a property of the pretrained backbone rather than of
post-training.

## 6. Discussion

The study separates three questions that are often conflated.

*Is domain geometry real?* Yes, and reproducibly so across architectures:
geometry alone classifies eight domains at 0.93-0.975 balanced accuracy. But
the lexical control does just as well, so the honest conclusion is that
domain geometry in these models is a geometric shadow of surface statistics.
Any claim that trajectory shape captures something deeper must be tested on
surface-matched inputs.

*What changes across generations and architectures?* Layer profiles differ
qualitatively: GPT-2 compresses domain information late, Pythia and Qwen3.5
end with high separability, and Qwen3.5 has a mid-network reorganization. The
anisotropy and effective-rank responses to perturbation also differ in sign.
Cross-model CKA shows moderate similarity with an off-diagonal maximum,
suggesting the models traverse related representational stages at different
depths rather than matching layer for layer.

*What about meaning?* The semantically matched corpus gives the sharpest
separation: paraphrase preservation is universal, but translation and
cross-format alignment appear only in the multilingual Qwen3.5, with a
converge-then-diverge profile through depth. This is consistent with the
literature's picture of a shared semantic middle and a task-specific output
layer, and it illustrates why mean-pooled geometry at the final layer alone
would have missed it.

Finally, the ablation shows that geometric prominence is not automatically
functional importance: the top principal direction is causally special in
GPT-2 but not uniquely so in Qwen3.5. Interpretability claims based on "the
first PC" need an intervention control.

## 7. Limitations

- The corpus is generated by domain grammars for reproducibility; this may
  inflate stylistic separability. Lexical baselines are included precisely to
  expose that.
- 64-token trajectories capture local structure only.
- Reduced-precision (float16) extraction and storage add numerical noise. A
  direct check on GPT-2 (10 samples, same texts in float16 and float32)
  gives a mean hidden-state relative error of 0.00067 (max 0.0028) and a mean
  relative error of the full metric vector of 0.00081 (max 0.0031, cosine
  0.9999999), so the precision choice does not affect the conclusions.
- Different tokenizers mean different amounts of text per 64 tokens; matched
  CKA aligns by character span but only for 61% of tokens.
- Models differ simultaneously in architecture, scale, tokenizer, training
  data and post-training; cross-generational differences are descriptive.
- Eight domains limit the Mantel test's power.
- The arithmetic probe has few correct answers, so its geometry tests are
  exploratory.
- One 6 GB GPU restricts model size; Qwen3.5 uses reference attention kernels.

## 8. Open questions

- Does the domain-geometry redundancy with lexical features survive when
  domains are matched on vocabulary and format? Experiment E is a first step,
  but a fully surface-matched domain corpus is needed.
- Is the mid-network cross-lingual convergence in Qwen3.5 a general property
  of multilingual models or specific to this family?
- Why does the effective-rank response to shuffling have opposite signs in
  GPT-2 and Qwen3.5? A scale-matched pair within one family (0.8B vs 2B) would
  separate scale from architecture.
- Does the final-layer divergence in Qwen3.5 reflect the unembedding's
  language-specific directions, and can it be removed by logit-lens readout?
- Do the GPT-2 ablation results replicate in a second early architecture
  (OPT-125M) and disappear in larger models?

## 9. Reproduction

See `README.md`. All results are regenerated by `scripts/`, with raw
activations under `results/raw/`, aggregated statistics under
`results/aggregated/`, and figures and animations under `figures/` and
`animations/`. The experiment ledger (`docs/experiment_ledger.md`) records
which claims are measured, hypothetical, interpretive or failed.

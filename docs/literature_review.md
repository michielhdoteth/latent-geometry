# Literature review: the geometry of language-model hidden-state trajectories

Compiled 2026-12-14. Every citation below comes from the verified research
ledger (`.workspace/research/literature_ledger_draft.md`) or its synthesis
notes, whose metadata was checked against the paper page or arXiv record.
Claims that could not be verified were omitted rather than guessed.

## 1. Scope

This review covers work needed to justify a cross-generational study of
hidden-state trajectory geometry: the residual stream as a geometric object,
anisotropy of contextual representations, intrinsic dimensionality of
representational manifolds, layer-wise representational evolution,
geometric interpretability, position/context disentanglement,
representation similarity across architectures, and the emergence of
structure during pretraining.

## 2. Transformer residual-stream geometry

The residual stream is best understood as a shared communication channel.
Elhage et al. (2021) show that every component reads from and writes to
subspaces of one additive stream, so a transformer can be decomposed into
paths whose virtual weights are products of write/read matrices. Because
writes are additive, the stream has a deeply linear structure and no
privileged basis. Two consequences matter here: a hidden-state trajectory is
a sequence of additive updates in a common vector space, and trajectory
metrics are basis-sensitive unless they are built from inner products.

Depth behaves less like a single sequential refinement than one might
assume. Veit et al. (2016) interpret ResNets as ensembles of shallow paths:
most gradient in a 110-layer network flows through paths only 10-34 layers
deep. Residual norms also grow with depth. StefanHex and TurnTrout (2023)
measure roughly exponential growth of residual-stream norms in GPT-2-XL
(mean per-layer factor about 1.045), and Gupta et al. (2024) give a
geometric account of why: LayerNorm removes the component along the uniform
vector, normalizes, and rescales by sqrt(d), so raw displacement between
layers is dominated by norm growth rather than by representational change.
Any path-length or curvature analysis must therefore be reported on
centered and scale-normalized states as well as raw ones.

The closest trajectory-level methodology is Bhattacharya and Kolli (2026),
who decompose each layer transition with orthogonal Procrustes into a
rotation and a non-rigid residual, and who normalize displacement by the
source norm. They find relative displacement is strongly layer-dependent
(larger early and late, quieter in the middle third) and nearly invariant
across inputs within a model. Their design motivates the separate reporting
of raw, centered and L2-normalized geometry in this project.

## 3. Contextual embedding anisotropy

Contextual representations occupy a narrow cone. Ethayarajh (2019)
quantifies this for BERT, ELMo and GPT-2: representations are anisotropic in
every layer, upper layers are more context-specific, under 5% of a word's
contextual variance is explained by a static embedding, and GPT-2's last
layer is so anisotropic that random words are nearly cosine-identical. The
standard remedy, used here, is to compare against a random-pair baseline and
to analyze centered representations.

Anisotropy also has an awkward microstructure. Timkey and van Schijndel
(2021) find that one to three "rogue dimensions" can dominate cosine
similarity and Euclidean distance (in XLNet layers 10-11 one dimension
contributes over 99% of expected cosine similarity), and that these
dimensions are not the behaviorally important ones. Standardization reveals
representational quality that raw cosine hides. Their result motivates the
participation-ratio, effective-rank and top-1-share metrics in this study:
a single dominant direction should be visible as a low effective rank and a
high top-1 eigenvalue share, not silently folded into a curvature estimate.

Whether anisotropy is architectural is contested. Godey et al. (2024) find
it across modalities and even in untrained Transformer layers, arguing that
self-attention itself induces it. Machina and Mercer (2024), using multiple
isotropy estimators on the Pythia suite and other models, find large Pythia
models isotropic by several metrics and show that mean centering improves
isotropy. The disagreement is useful: anisotropy must be measured per
model and per layer, never assumed, which is what the raw-mode metrics do
here.

## 4. Representational manifolds and intrinsic dimensionality

Neural representations lie on manifolds far thinner than their width.
Ansuini et al. (2019) apply the TwoNN estimator layer by layer to CNN
activations and find intrinsic dimension orders of magnitude below layer
width, following a "hunchback" profile that rises and then falls; the last
hidden layer's ID predicts test accuracy, and the profile is absent in
untrained or label-randomized networks. Pope et al. (2021) examine
estimator behavior and the ID-learning relationship for images. Valeriani et
al. (2023) study large transformer representations and describe
expand-contract phases through depth, reading ID minima as semantically
meaningful layers.

Three methodological lessons carry over. First, ID estimators are biased in
finite samples and must be validated on synthetic data of known dimension;
this project does exactly that (a Gaussian cloud of dimension d is recovered
by the TwoNN MLE before any model is touched). Second, ID is a property of a
point set, so the trajectory-length T and the pooling choice must be fixed
and reported. Third, an ID profile through depth is informative mainly by its
shape (expansion and contraction phases), which motivates reporting it per
relative depth.

## 5. Layer-wise representation evolution

CKA (Kornblith et al., 2019) is the standard similarity measure between
representations of the same inputs at different depths or in different
models. It is invariant to orthogonal transforms and isotropic scaling, and
it was introduced with explicit caveats about what such invariances do and do
not license. Nguyen et al. (2021) use it to show that wide and deep networks
learn representations with block structure, and Sun et al. (2024) describe
transformer layers as "painters": middle layers often perform similar,
order-robust functions. The per-layer CKA matrix in this study reproduces
that picture quantitatively: a high adjacent-CKA plateau with a small number
of sharp transitions.

A complementary line reads out intermediate layers. The logit lens
(nostalgebraist, 2020) and the tuned lens (Belrose et al., 2023) decode the
residual stream after each layer into token predictions, showing that
latent predictions sharpen gradually rather than at a single layer. The
present study does not train a tuned lens; it instead tracks geometric
quantities that are independent of any readout, and uses the LM loss as the
capability anchor.

## 6. Geometric interpretability

Modern geometric interpretability treats features as directions. Park et
al. (2024) formalize the linear representation hypothesis: semantic
properties correspond to directions, and intervention is an inner product.
Li et al. (2024) examine the geometry of concepts in sparse autoencoder
feature space and report non-isotropic structure, parallelogram-like
arrangements and lobes. Engels et al. (2024) show that not all features are
one-dimensional: some are circular, occupying multi-dimensional subspaces.
Gurnee and Tegmark (2024) find linearly decodable and causally implicated
directions for space and time, and Marks and Tegmark (2024) do the same for
truth.

This work establishes that low-dimensional geometric structure is real and
causally relevant, but it mostly analyzes single directions or SAE
dictionaries at chosen layers. It does not characterize the shape of a
trajectory through many layers. That is the gap the present study targets,
and it is why the intervention in Experiment G ablates a principal direction
rather than merely correlating with it.

## 7. Position and context disentanglement

Positional information is learned even without explicit encodings. Haviv et
al. (2022) show that transformer LMs without positional encodings still learn
positional information, and Kazemnejad et al. (2023) find that NoPE
generalizes better in length than explicit schemes. For a trajectory study
this means position is a confound that cannot be removed by architecture
choice; it must be controlled by matched-length corpora and by reporting
position-independent (centered) metrics. All samples here are truncated to a
fixed token length, and the random-token and token-shuffled controls hold the
token multiset fixed while destroying order.

## 8. Representation similarity across architectures

CKA (Kornblith et al., 2019) is the most-used similarity index across
architectures, with the important caveat that it can be high for
representations that are not functionally equivalent. Lenc and Vedaldi
(2015) measure equivariance and equivalence directly, and Bansal et al.
(2021) revisit model stitching and show that stitching results depend on the
stitching method, so similarity metrics must be triangulated. This project
therefore reports linear CKA, RBF CKA, Procrustes residual and top-k subspace
overlap together, and never treats any single index as decisive.

Cross-tokenizer comparison adds a further constraint: rows of the two
activation matrices are only comparable if they cover the same characters.
The alignment used here matches token spans by character-span IoU and keeps
one-to-one pairs, which is the minimum needed for a valid matched-token CKA.

## 9. Emergence of structure during pretraining

The Pythia suite (Biderman et al., 2023) provides many checkpoints of the
same architecture, data order and hyperparameters, making it the standard instrument for training-dynamics questions. Diehl Martinez et al. (2024)
apply CKA to checkpoint trajectories and describe convergence toward
stable layer-wise structure over training. Two cautions carry over from the
capability literature: emergent-looking jumps can be artifacts of metric
choice (Wei et al., 2022 versus Schaeffer et al., 2023), so continuous
geometric metrics rather than thresholded accuracy should be tracked; and
checkpoint comparisons confound optimization progress with data exposure
only if the suite changes more than one factor, which Pythia deliberately
does not.

## 10. Synthesis: established, contested, unknown

Established: residual streams are additive, anisotropic and norm-growing;
intrinsic dimension is far below width and has a characteristic depth
profile; CKA is a useful but non-decisive similarity index; features
implemented as directions are causally real; checkpoint suites support
training-dynamics studies.

Contested: whether anisotropy is inherent to attention or family-specific;
whether ID minima mark semantic layers; how much of layer-to-layer change is
a rigid rotation versus a non-rigid rewrite.

Unknown, and directly addressed here: whether information domains leave
reproducible trajectory-level geometric signatures beyond lexical and
format statistics; how those signatures are distributed across depth; whether
they persist across model generations and architectures; when they emerge
during pretraining; whether geometry tracks meaning across surface forms
(paraphrase, translation, prose/math/code); how controlled perturbations move
geometry; and whether a geometric direction has a measurable causal effect on
loss beyond random directions.

## 11. Gaps and research questions

1. No verified study jointly tracks multiple geometric metrics (path,
   curvature, spectral, ID, anisotropy) on the same activations across models.
2. No verified study compares trajectory geometry across model generations
   with explicit tokenizer alignment and relative-depth normalization.
3. Position-content decomposition of residual-stream displacement is largely
   unaddressed.
4. Geometry under input perturbation, and its relation to semantic
   preservation, is not covered in the verified literature.
5. Anisotropy is contested, so per-layer standardization and random baselines
   are mandatory before any trajectory claim.
6. Capability curves are metric-sensitive, so continuous geometric metrics
   are preferable to thresholded accuracy.

These questions define the experimental program in `docs/methods.md`.

## References (verified entries)

Ansuini, A., Laio, A., Macke, J. H., & Zoccolan, D. (2019). Intrinsic
dimension of data representations in deep neural networks. NeurIPS 32.
arXiv:1905.12784.

Bansal, Y., Nakkiran, P., & Barak, B. (2021). Revisiting model stitching.
NeurIPS. arXiv:2106.07682.

Belrose, N., Furman, Z., Smith, L., Halawi, D., Ostrovsky, I., McKinney, L.,
et al. (2023). Eliciting latent predictions from transformers with the tuned
lens. arXiv:2303.08112.

Bhattacharya, S., & Kolli, R. (2026). An analysis of residual-stream
geometry across transformer depth. arXiv:2607.18348.

Biderman, S., et al. (2023). Pythia: A suite for analyzing large language
models across training and scaling. ICML. arXiv:2304.01373.

Diehl Martinez, R., Lesci, P., & Buttery, P. (2024). Tending towards
stability. Findings of EMNLP.

Elhage, N., Nanda, N., Olsson, C., et al. (2021). A mathematical framework
for transformer circuits. Transformer Circuits Thread.
https://transformer-circuits.pub/2021/framework

Engels, J., Michaud, E. J., Liao, I., Gurnee, W., & Tegmark, M. (2024). Not
all language model features are one-dimensionally linear. ICLR 2025.
arXiv:2405.14860.

Ethayarajh, K. (2019). How contextual are contextualized word
representations? EMNLP-IJCNLP 2019, 55-65. arXiv:1909.00512.

Godey, N., de la Clergerie, E., & Sagot, B. (2024). Anisotropy is inherent to
self-attention in transformers. EACL 2024, 35-48. arXiv:2401.12143.

Gupta, A., Ozdemir, A., & Anumanchipalli, G. (2024). Re-introducing
LayerNorm: Geometric meaning, irreversibility and a comparative study with
RMSNorm. arXiv:2409.12951.

Gurnee, W., & Tegmark, M. (2024). Language models represent space and time.
ICLR. arXiv:2310.02207.

Haviv, A., Ram, O., Press, O., Izsak, P., & Levy, O. (2022). Transformer
language models without positional encodings still learn positional
information. Findings of EMNLP. arXiv:2203.16634.

Kazemnejad, A., Padhi, I., Ramamurthy, K. N., Das, P., & Tenney, I. (2023).
The impact of positional encoding on length generalization. NeurIPS.
arXiv:2305.19466.

Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019). Similarity of
neural network representations revisited. ICML. arXiv:1905.00414.

Lenc, K., & Vedaldi, A. (2015). Understanding image representations by
measuring their equivariance and equivalence. CVPR. arXiv:1411.5908.

Li, Y., Michaud, E. J., Baek, D. D., Engels, J., Sun, X., & Tegmark, M.
(2024). The geometry of concepts: Sparse autoencoder feature structure.
arXiv:2410.19750.

Machina, A., & Mercer, R. E. (2024). Anisotropy is not inherent to
transformers. NAACL 2024, 4892-4907.

Marks, S., & Tegmark, M. (2024). The geometry of truth. COLM.
arXiv:2310.06824.

Nguyen, T., Raghu, M., & Kornblith, S. (2021). Do wide and deep networks
learn the same things? ICLR. arXiv:2010.15327.

nostalgebraist (2020). Interpreting GPT: the logit lens. LessWrong.

Park, K., Choe, Y. J., & Veitch, V. (2024). The linear representation
hypothesis and the geometry of LLMs. ICML. arXiv:2311.03658.

Pope, P., Zhu, C., Abdelkader, A., Goldblum, M., & Goldstein, T. (2021). The
intrinsic dimension of images and its impact on learning. ICLR.
arXiv:2104.08894.

Schaeffer, R., Miranda, B., & Koyejo, S. (2023). Are emergent abilities of
large language models a mirage? NeurIPS.

StefanHex, & TurnTrout (2023). Residual stream norms grow exponentially
over the forward pass. Alignment Forum.

Sun, G., Pickett, J., Nain, A., & Jones, L. (2024). Transformer layers as
painters. arXiv:2407.09298.

Timkey, W., & van Schijndel, M. (2021). All bark and no bite: Rogue
dimensions in transformer language models. EMNLP 2021, 4527-4546.
arXiv:2109.04404.

Valeriani, L., et al. (2023). The geometry of hidden representations of
large transformer models. NeurIPS. arXiv:2302.00294.

Veit, A., Wilber, M. J., & Belongie, S. (2016). Residual networks behave
like ensembles of relatively shallow networks. NeurIPS 29. arXiv:1605.06431.

Wei, J., et al. (2022). Emergent abilities of large language models.
arXiv:2206.07682.

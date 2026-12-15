"""Semantically matched texts expressed in different forms.

Three equivalence types:
  format      the same idea as prose, mathematics, or code
  paraphrase  the same proposition in different words
  translation the same sentence in different natural languages

These are used by Experiment E to separate meaning from surface form.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Variant:
    group_id: str
    relation: str
    variant_id: str
    form: str
    text: str


def _g(group: str, relation: str, entries: list[tuple[str, str, str]]) -> list[Variant]:
    return [Variant(group, relation, f"{group}.{form}", form, text) for form, text in entries]


PAIRED: list[Variant] = sum(
    [
        _g(
            "sum_of_squares",
            "format",
            [
                ("prose", "The sum of squares of a list of numbers is obtained by squaring each number and adding all the squared values together into a single total."),
                ("math", "S(x) = sum_{i=1}^{n} x_i^2, where x = (x_1, ..., x_n) is a vector of real numbers."),
                ("code", "def sum_of_squares(xs):\n    total = 0\n    for x in xs:\n        total += x * x\n    return total"),
            ],
        ),
        _g(
            "compound_interest",
            "format",
            [
                ("prose", "Compound interest is the amount a principal grows to when interest is added repeatedly, so that each period earns interest on the previous interest as well."),
                ("math", "A(t) = P (1 + r/n)^{nt}, where P is the principal, r the annual rate, n the compounding frequency and t the time in years."),
                ("code", "def compound(principal, rate, periods, years):\n    return principal * (1 + rate / periods) ** (periods * years)"),
            ],
        ),
        _g(
            "binary_search",
            "format",
            [
                ("prose", "Binary search finds a target in a sorted list by repeatedly comparing the middle element and discarding the half that cannot contain the target."),
                ("math", "T(n) = T(n/2) + O(1) implies T(n) = O(log n) for the recurrence of binary search."),
                ("code", "def binary_search(xs, target):\n    lo, hi = 0, len(xs) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if xs[mid] == target:\n            return mid\n        if xs[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1"),
            ],
        ),
        _g(
            "gradient_descent",
            "format",
            [
                ("prose", "Gradient descent minimizes a function by repeatedly stepping in the direction opposite to its gradient, with a step size that controls how far each update moves."),
                ("math", "theta_{k+1} = theta_k - eta * grad L(theta_k), for a learning rate eta > 0."),
                ("code", "def step(theta, grad, lr):\n    return [t - lr * g for t, g in zip(theta, grad)]"),
            ],
        ),
        _g(
            "dot_product",
            "format",
            [
                ("prose", "The dot product multiplies corresponding entries of two vectors and adds the products, measuring how much one vector points along the other."),
                ("math", "a . b = sum_{i=1}^{n} a_i b_i = ||a|| ||b|| cos(theta)."),
                ("code", "def dot(a, b):\n    return sum(x * y for x, y in zip(a, b))"),
            ],
        ),
        _g(
            "normal_distribution",
            "format",
            [
                ("prose", "The normal distribution is a symmetric bell-shaped probability distribution determined by its mean, which sets the center, and its variance, which sets the spread."),
                ("math", "p(x) = 1 / (sigma sqrt(2 pi)) * exp(-(x - mu)^2 / (2 sigma^2))."),
                ("code", "import math\n\ndef normal_pdf(x, mu=0.0, sigma=1.0):\n    z = (x - mu) / sigma\n    return math.exp(-0.5 * z * z) / (sigma * math.sqrt(2 * math.pi))"),
            ],
        ),
        _g(
            "sorting",
            "format",
            [
                ("prose", "Sorting arranges the elements of a collection so that each element is no greater than the one that follows it, usually by repeatedly selecting or merging ordered pieces."),
                ("math", "A permutation pi of indices is a sorted order iff a_{pi(1)} <= a_{pi(2)} <= ... <= a_{pi(n)}."),
                ("code", "def is_sorted(xs):\n    return all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))"),
            ],
        ),
        _g(
            "paraphrase_geometry",
            "paraphrase",
            [
                ("v1", "Hidden-state trajectories in deep networks trace out low-dimensional curves whose shape carries information about the input."),
                ("v2", "The path that a language model's internal representations follow is a curve of surprisingly low dimension, and its shape depends on what the model is reading."),
                ("v3", "Inside a transformer, the sequence of activations forms a geometric object: a thin, curved manifold that encodes properties of the text."),
            ],
        ),
        _g(
            "paraphrase_evidence",
            "paraphrase",
            [
                ("v1", "The effect was small but consistent across held-out samples, so we treat it as tentative evidence rather than a confirmed mechanism."),
                ("v2", "Although the measured difference is modest, it replicates on data the analysis never saw; we therefore regard it as suggestive, not established."),
                ("v3", "Held-out evaluation shows a reliable though weak signal, which we interpret cautiously as a hypothesis worth testing further."),
            ],
        ),
        _g(
            "paraphrase_limits",
            "paraphrase",
            [
                ("v1", "We cannot exclude tokenization as a confound because the models segment text differently."),
                ("v2", "A possible confound is that each model splits the same passage into a different number of tokens, and we have not ruled this out."),
                ("v3", "Since tokenizers disagree about word boundaries, part of any cross-model difference may be an artifact of segmentation rather than computation."),
            ],
        ),
        _g(
            "translation_weather",
            "translation",
            [
                ("en", "The weather changed suddenly, and the streets filled with water before anyone could find shelter."),
                ("es", "El tiempo cambio de repente, y las calles se llenaron de agua antes de que nadie pudiera encontrar refugio."),
                ("fr", "Le temps a change brusquement, et les rues se sont remplies d'eau avant que quiconque puisse trouver un abri."),
                ("de", "Das Wetter schlug plotzlich um, und die Strassen fuellten sich mit Wasser, bevor jemand Schutz finden konnte."),
            ],
        ),
        _g(
            "translation_research",
            "translation",
            [
                ("en", "We measured how the representation changed across layers, and the results were stable across random seeds."),
                ("es", "Medimos como cambiaba la representacion entre capas, y los resultados fueron estables entre semillas aleatorias."),
                ("fr", "Nous avons mesure comment la representation changeait selon les couches, et les resultats etaient stables selon les graines aleatoires."),
                ("de", "Wir haben gemessen, wie sich die Reprasentation ueber die Schichten veraenderte, und die Ergebnisse waren ueber Zufallsstartwerte hinweg stabil."),
            ],
        ),
        _g(
            "translation_logic",
            "translation",
            [
                ("en", "If every sample is independent, then the variance of the sum equals the sum of the variances."),
                ("es", "Si cada muestra es independiente, entonces la varianza de la suma es igual a la suma de las varianzas."),
                ("fr", "Si chaque echantillon est independant, alors la variance de la somme egale la somme des variances."),
                ("de", "Wenn jede Stichprobe unabhaengig ist, dann ist die Varianz der Summe gleich der Summe der Varianzen."),
            ],
        ),
    ],
    [],
)


def groups() -> dict[str, list[Variant]]:
    out: dict[str, list[Variant]] = {}
    for v in PAIRED:
        out.setdefault(v.group_id, []).append(v)
    return out

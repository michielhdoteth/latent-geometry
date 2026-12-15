"""Cross-model token alignment and matched-token CKA."""
from __future__ import annotations

import numpy as np


def match_token_spans(
    a_offsets: np.ndarray, b_offsets: np.ndarray, min_iou: float = 0.5
) -> list[tuple[int, int]]:
    """Greedy one-to-one matching of token spans by character-span IoU.

    Tokenizers segment the same text differently. Matching spans by IoU
    gives pairs that cover the same characters in both models, which is the
    only sound way to align token-level representations across tokenizers.
    """
    pairs: list[tuple[int, int, float]] = []
    for i, (s, e) in enumerate(np.asarray(a_offsets)):
        if e <= s:
            continue
        best_j, best_iou = -1, 0.0
        for j, (s2, e2) in enumerate(np.asarray(b_offsets)):
            if e2 <= s2:
                continue
            inter = max(0, min(e, e2) - max(s, s2))
            if inter <= 0:
                continue
            union = max(e, e2) - min(s, s2)
            iou = inter / max(union, 1)
            if iou > best_iou:
                best_j, best_iou = j, iou
        if best_j >= 0 and best_iou >= min_iou:
            pairs.append((i, best_j, best_iou))
    pairs.sort(key=lambda p: -p[2])
    used_b: set[int] = set()
    out: list[tuple[int, int]] = []
    for i, j, _ in sorted(pairs, key=lambda p: p[0]):
        if j not in used_b:
            out.append((i, j))
            used_b.add(j)
    return out


def matched_token_cka(
    hidden_a: np.ndarray, offsets_a: np.ndarray, hidden_b: np.ndarray, offsets_b: np.ndarray,
    layer_a: int, layer_b: int, min_iou: float = 0.5,
) -> tuple[float, int]:
    """Linear CKA between two models at given layers on matched tokens."""
    from .similarity import linear_cka

    pairs = match_token_spans(offsets_a, offsets_b, min_iou)
    if len(pairs) < 8:
        return float("nan"), len(pairs)
    ia = [p[0] for p in pairs]
    ib = [p[1] for p in pairs]
    X = hidden_a[layer_a][ia].astype(np.float64)
    Y = hidden_b[layer_b][ib].astype(np.float64)
    return linear_cka(X, Y), len(pairs)

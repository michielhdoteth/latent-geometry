"""Tests for cross-tokenizer span alignment."""
import numpy as np

from latent_geom.metrics.alignment import match_token_spans


def test_identity_alignment():
    off = np.array([[0, 3], [3, 6], [6, 10]])
    pairs = match_token_spans(off, off)
    assert pairs == [(0, 0), (1, 1), (2, 2)]


def test_shifted_segmentation():
    a = np.array([[0, 4], [4, 9], [9, 12]])
    b = np.array([[0, 2], [2, 4], [4, 7], [7, 9], [9, 12]])
    pairs = match_token_spans(a, b)
    assert (0, 1) in pairs or (0, 0) in pairs
    assert (2, 4) in pairs
    # one-to-one: no repeated b index
    assert len({j for _, j in pairs}) == len(pairs)


def test_no_alignment_for_disjoint():
    a = np.array([[0, 2]])
    b = np.array([[5, 7]])
    assert match_token_spans(a, b) == []


def test_zero_length_spans_ignored():
    a = np.array([[0, 0], [0, 3]])
    b = np.array([[0, 3]])
    assert match_token_spans(a, b) == [(1, 0)]

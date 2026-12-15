"""Tests for the statistical inference utilities."""
import numpy as np

from latent_geom.stats import (
    bh_correction,
    bootstrap_ci,
    cliffs_delta,
    cohen_d,
    permutation_test,
)


def test_bootstrap_ci_covers_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(5.0, 1.0, size=200)
    est, lo, hi = bootstrap_ci(x, n_boot=500, seed=0)
    assert abs(est - x.mean()) < 1e-12
    assert lo < 5.0 < hi
    assert hi - lo < 1.0


def test_permutation_test_detects_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 1.0, 40)
    b = rng.normal(0.0, 1.0, 40)
    res = permutation_test(a, b, n_perm=2000, seed=0)
    assert res["p_value"] < 0.01
    assert res["effect"] > 0
    assert res["stat"] > 0.5


def test_permutation_test_null_is_not_extreme():
    rng = np.random.default_rng(1)
    a = rng.normal(size=30)
    b = rng.normal(size=30)
    res = permutation_test(a, b, n_perm=1000, seed=1)
    assert res["p_value"] > 0.01


def test_bh_correction_known():
    q = bh_correction([0.01, 0.04, 0.03, 0.20])
    # sorted: .01,.03,.04,.20 -> q = p*m/i with monotone correction
    assert np.all(q >= np.array([0.01, 0.04, 0.03, 0.20]) - 1e-12)
    assert np.all(q <= 1.0)
    assert q[0] <= q[3]


def test_cliffs_delta_and_cohen_d():
    a = np.array([3.0, 4.0, 5.0, 6.0])
    b = np.array([1.0, 2.0, 2.5, 3.0])
    assert cliffs_delta(a, b) > 0.8
    assert cliffs_delta(b, a) < -0.8
    assert cohen_d(a, b) > 1.0
    assert np.isnan(cliffs_delta(np.array([]), b))

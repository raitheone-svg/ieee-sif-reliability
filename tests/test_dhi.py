import numpy as np
from src.algorithms import dhi


def test_divergences_nonneg_and_js_bounded():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 2000); b = rng.normal(3, 1, 2000)
    assert dhi.psi(a, b) > 0
    assert 0.0 <= dhi.js_divergence(a, b) <= 1.0 + 1e-9
    assert dhi.js_divergence(a, a) < 0.05


def test_dhi_increases_with_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 3000)
    d_small = dhi.compute_dhi(ref, rng.normal(0.2, 1, 500), ref, rng.normal(0.2, 1, 500))
    d_big = dhi.compute_dhi(ref, rng.normal(4, 1, 500), ref, rng.normal(4, 1, 500))
    assert d_big["dhi"] > d_small["dhi"]


def test_should_retrain_and_rul():
    hist = [0.05, 0.1, 0.15, 0.2]
    assert dhi.estimate_rul_windows(hist, 0.3) > 0
    assert dhi.should_retrain([0.35], 0.3, 2) is True
    assert dhi.should_retrain([0.0], 0.3, 0) is False

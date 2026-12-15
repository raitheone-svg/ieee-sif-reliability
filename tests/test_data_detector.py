import numpy as np
from src.data import smd
from src.algorithms import detector as det


def test_label_events():
    y = np.array([0, 1, 1, 0, 0, 1, 0])
    assert det.label_events(y) == [(1, 2), (5, 5)]


def test_hygiene_and_split():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (100, 5)); X[:, 2] = 7.0  # constant column
    p = smd.hygiene_fit(X)
    Y = smd.hygiene_apply(X, p)
    assert Y.shape[1] == 4            # constant column dropped
    tr, val = smd.time_aware_val_split(X, 0.2)
    assert len(tr) + len(val) == len(X) and len(val) == 20


def test_detector_fit_score_and_stats():
    rng = np.random.default_rng(0)
    train = rng.normal(0, 1, (500, 6))
    test = np.vstack([rng.normal(0, 1, (200, 6)), rng.normal(5, 1, (40, 6))])
    labels = np.r_[np.zeros(200), np.ones(40)].astype(int)
    d = det.fit_detector(train, 3)
    s = d.score(test)
    assert s.shape == (240,)
    assert s[200:].mean() > s[:200].mean()      # anomalies score higher
    grid = det.threshold_grid(d.score(train), 10)
    ev = det.label_events(labels)
    st = det.detector_stats_at(s, labels, grid[5], ev, 60.0)
    assert 0.0 <= st["p_fp"] <= 1.0 and 0.0 <= st["p_fn_event"] <= 1.0
    assert det.auc(s, labels) > 0.8

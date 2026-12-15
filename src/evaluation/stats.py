"""Statistical tests and confidence intervals."""
from __future__ import annotations
import numpy as np
from scipy import stats as sps


def wilcoxon_test(a, b) -> dict:
    """Paired Wilcoxon signed-rank; returns stat and two-sided p."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = a - b
    if np.allclose(d, 0):
        return {"stat": 0.0, "p": 1.0, "n": int(len(a))}
    try:
        s, p = sps.wilcoxon(a, b, zero_method="wilcox", correction=False,
                            alternative="two-sided", mode="auto")
    except ValueError:
        s, p = float("nan"), 1.0
    return {"stat": float(s), "p": float(p), "n": int(len(a))}


def bootstrap_ci(x, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjusted p-values for a dict {name: p}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items); adj = {}
    prev = 0.0
    for i, (name, p) in enumerate(items):
        a = min(1.0, (m - i) * p)
        a = max(a, prev); prev = a
        adj[name] = float(a)
    return adj

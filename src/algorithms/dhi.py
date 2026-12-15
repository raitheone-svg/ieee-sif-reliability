"""Label-free Detector Health Index (DHI) and RUL estimation (Section III-G/H)."""
from __future__ import annotations
import numpy as np


def _hist(ref: np.ndarray, cur: np.ndarray, bins: int):
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(ref, bins=edges)[0].astype(float) + 1e-6
    a = np.histogram(cur, bins=edges)[0].astype(float) + 1e-6
    return e / e.sum(), a / a.sum()


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    e, a = _hist(ref, cur, bins)
    return float(np.sum((a - e) * np.log(a / e)))


def js_divergence(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    e, a = _hist(ref, cur, bins)
    m = 0.5 * (e + a)
    kl = lambda p, q: np.sum(p * np.log(p / q))
    js = 0.5 * kl(e, m) + 0.5 * kl(a, m)
    return float(js / np.log(2))                      # normalized to [0,1]


def conformal_nonconformity(ref_scores: np.ndarray, cur_scores: np.ndarray) -> float:
    """Mean quantile rank of current scores within the reference distribution."""
    ranks = np.searchsorted(np.sort(ref_scores), cur_scores, side="right")
    return float(np.mean(ranks) / max(len(ref_scores), 1))


def compute_dhi(ref_scores, cur_scores, ref_feat, cur_feat, bins: int = 10) -> dict:
    psi_s = psi(ref_scores, cur_scores, bins)
    psi_f = psi(ref_feat, cur_feat, bins)
    js_s = js_divergence(ref_scores, cur_scores, bins)
    nc = conformal_nonconformity(ref_scores, cur_scores)
    dhi = 0.35 * np.tanh(psi_s) + 0.25 * np.tanh(psi_f) + 0.25 * js_s + 0.15 * max(nc - 0.5, 0) * 2
    return {"psi_score": psi_s, "psi_feat": psi_f, "js": js_s, "nc": nc,
            "dhi": float(np.clip(dhi, 0.0, 1.0))}


def estimate_rul_windows(dhi_history: list[float], threshold: float,
                         max_windows: int = 50) -> float:
    """First-passage estimate: windows until the DHI trend crosses threshold."""
    y = np.asarray(dhi_history, dtype=float)
    if y[-1] >= threshold:
        return 0.0
    if len(y) < 2:
        return float(max_windows)
    x = np.arange(len(y))
    slope, intercept = np.polyfit(x, y, 1)
    if slope <= 1e-9:
        return float(max_windows)
    x_cross = (threshold - intercept) / slope
    return float(np.clip(x_cross - x[-1], 0.0, max_windows))


def should_retrain(dhi_history: list[float], threshold: float,
                   rul_horizon: float) -> bool:
    if not dhi_history:
        return False
    if dhi_history[-1] >= threshold:
        return True
    return estimate_rul_windows(dhi_history, threshold) <= rul_horizon

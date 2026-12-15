"""PCA reconstruction anomaly detector and detector-level statistics.

The detector is intentionally lightweight (a genuinely fitted PCA reconstruction
model) so the full closed-loop pipeline runs end-to-end. The deep OmniAnomaly
detector can be dropped in behind the same interface; nothing downstream changes.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score


@dataclass
class FittedDetector:
    scaler: StandardScaler
    pca: PCA

    def score(self, X: np.ndarray) -> np.ndarray:
        """Per-row reconstruction error (higher = more anomalous)."""
        Xs = self.scaler.transform(X)
        Z = self.pca.transform(Xs)
        Xr = self.pca.inverse_transform(Z)
        return np.sqrt(np.mean((Xs - Xr) ** 2, axis=1))


def fit_detector(train_fit: np.ndarray, n_components: int) -> FittedDetector:
    scaler = StandardScaler().fit(train_fit)              # fit on TRAIN only
    k = int(min(n_components, train_fit.shape[1]))
    pca = PCA(n_components=k, random_state=0).fit(scaler.transform(train_fit))
    return FittedDetector(scaler=scaler, pca=pca)


def label_events(labels: np.ndarray) -> list[tuple[int, int]]:
    """Return (start, end_inclusive) index pairs for contiguous anomaly runs."""
    events = []
    in_evt = False
    start = 0
    for i, v in enumerate(labels):
        if v and not in_evt:
            in_evt, start = True, i
        elif not v and in_evt:
            in_evt = False
            events.append((start, i - 1))
    if in_evt:
        events.append((start, len(labels) - 1))
    return events


def threshold_grid(train_scores: np.ndarray, n: int) -> np.ndarray:
    """Candidate thresholds as quantiles of the TRAIN score distribution."""
    qs = np.linspace(0.50, 0.9995, n)
    grid = np.quantile(train_scores, qs)
    return np.unique(grid)


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def ece(scores: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error of min-max-normalized scores as probabilities."""
    s = scores.astype(float)
    rng = s.max() - s.min()
    p = (s - s.min()) / rng if rng > 0 else np.zeros_like(s)
    edges = np.linspace(0, 1, n_bins + 1)
    e, n = 0.0, len(p)
    for b in range(n_bins):
        m = (p >= edges[b]) & (p < edges[b + 1] if b < n_bins - 1 else p <= edges[b + 1])
        if m.sum() == 0:
            continue
        e += (m.sum() / n) * abs(labels[m].mean() - p[m].mean())
    return float(e)


def detector_stats_at(scores: np.ndarray, labels: np.ndarray, tau: float,
                      events: list[tuple[int, int]], cadence_s: float) -> dict:
    """Event-level miss rate and detection latency, plus point-level FP/recall/F1."""
    fired = scores > tau
    pos = labels == 1
    neg = ~pos
    # Point-level
    tp = int(np.sum(fired & pos)); fp = int(np.sum(fired & neg))
    fn = int(np.sum(~fired & pos))
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    p_fp = fp / max(int(neg.sum()), 1)
    # Event-level miss + detection latency (in seconds)
    missed = 0
    latencies_s = []
    for (s0, s1) in events:
        hit = np.nonzero(fired[s0:s1 + 1])[0]
        if hit.size == 0:
            missed += 1
        else:
            latencies_s.append(float(hit[0]) * cadence_s)
    n_evt = max(len(events), 1)
    p_fn_event = missed / n_evt
    mu_fp_per_h = p_fp * (3600.0 / cadence_s)
    return {
        "tau": float(tau), "p_fn_event": p_fn_event, "p_fp": p_fp,
        "mu_fp_per_h": mu_fp_per_h, "recall": recall, "precision": precision,
        "f1": f1, "latencies_s": np.array(latencies_s),
        "n_events": len(events), "n_missed": missed,
    }

"""Aggregation helpers for experiment metrics."""
from __future__ import annotations
import numpy as np

KEYS = ["availability", "annual_downtime_h", "pfd", "str_per_h", "cost", "f1", "retrains"]


def mean_dict(dicts: list[dict]) -> dict:
    return {k: float(np.mean([d[k] for d in dicts])) for k in KEYS if k in dicts[0]}


def agg_seeds(per_seed: list[dict]) -> dict:
    out = {}
    for k in per_seed[0]:
        v = np.array([d[k] for d in per_seed], dtype=float)
        out[k + "_mean"] = float(np.mean(v))
        out[k + "_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    return out

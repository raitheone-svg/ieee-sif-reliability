"""Method / baseline definitions (Section IV-D)."""
from __future__ import annotations

METHODS = {
    "reactive_hpa": {
        "label": "Reactive HPA", "rule": "quantile", "quantile": 0.90,
        "reactive": True, "adaptive_tau": False, "retrain": False,
    },
    "f1_optimal": {
        "label": "F1-optimal detector", "rule": "f1",
        "reactive": False, "adaptive_tau": False, "retrain": False,
    },
    "cost_sensitive": {
        "label": "Cost-sensitive threshold", "rule": "cost",
        "reactive": False, "adaptive_tau": False, "retrain": False,
    },
    "avail_static": {
        "label": "Availability-aware (ours, static)", "rule": "availability",
        "reactive": False, "adaptive_tau": False, "retrain": False,
    },
    "avail_dhi": {
        "label": "Availability-aware + DHI (ours, full)", "rule": "availability",
        "reactive": False, "adaptive_tau": True, "retrain": True,
    },
}

METHOD_ORDER = ["reactive_hpa", "f1_optimal", "cost_sensitive",
                "avail_static", "avail_dhi"]


def _full_method():
    m = dict(METHODS["avail_dhi"]); m["retrain_mode"] = "dhi"; return m


ABLATIONS = {
    "full": _full_method(),
    "no_latency": {**_full_method(), "ignore_latency": True},
    "no_spurious": {**_full_method(), "ignore_spurious_obj": True},
    "static_tau": {**_full_method(), "adaptive_tau": False},
    "scheduled_retrain": {**_full_method(), "retrain_mode": "fixed"},
    "run_to_failure": {**_full_method(), "retrain": False, "retrain_mode": "none"},
}
ABLATION_ORDER = ["full", "no_latency", "no_spurious", "static_tau",
                  "scheduled_retrain", "run_to_failure"]

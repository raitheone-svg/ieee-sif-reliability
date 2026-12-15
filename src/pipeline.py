"""End-to-end pipeline: build machine models and run the five experiments."""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.data.smd import (list_machines, load_machine, hygiene_fit, hygiene_apply,
                          time_aware_val_split)
from src.algorithms.detector import (fit_detector, label_events, threshold_grid,
                                      detector_stats_at)
from src.algorithms import sif_model as sm
from src.algorithms.simulator import run_closed_loop
from src.algorithms.baselines import METHODS, METHOD_ORDER, ABLATIONS, ABLATION_ORDER
from src.evaluation.metrics import mean_dict, agg_seeds, KEYS
from src.evaluation.stats import wilcoxon_test, holm
from src.utils.seedutil import rng_for


# ---------- model building ----------

def _subsample(X, labels, max_len):
    n = X.shape[0]
    if max_len and n > max_len:
        k = int(np.ceil(n / max_len))
        X = X[::k]
        labels = None if labels is None else labels[::k]
    return X, labels


def machines_list(cfg, root):
    sel = cfg["data"]["machines"]
    return list_machines(root) if sel == "all" else list(sel)


def build_machine_model(root, name, cfg, noise_sigma=0.0, missing_frac=0.0,
                        test_name=None):
    m = load_machine(root, name)
    hp = hygiene_fit(m.train)
    tr = hygiene_apply(m.train, hp)
    if test_name is None:
        test_raw, labels = m.test, m.labels
    else:
        mt = load_machine(root, test_name)
        test_raw, labels = mt.test, mt.labels
    te = hygiene_apply(test_raw, hp)
    rng = rng_for(abs(hash(name)) % (2 ** 31))
    if missing_frac > 0:
        mask = rng.random(te.shape) < missing_frac
        te = te.copy(); te[mask] = np.nan
        te = np.where(np.isfinite(te), te, np.nanmedian(tr, axis=0))
    if noise_sigma > 0:
        te = te + rng.normal(0, noise_sigma, size=te.shape) * (np.std(tr, 0) + 1e-9)
    tr, _ = _subsample(tr, None, cfg["data"].get("max_train_len"))
    te, labels = _subsample(te, labels, cfg["data"].get("max_test_len"))
    tr_fit, _val = time_aware_val_split(tr, cfg["data"]["val_frac"])
    det = fit_detector(tr_fit, cfg["detector"]["n_components"])
    return {
        "name": name, "features_test": te, "labels": labels,
        "detector0": det, "train_scores0": det.score(tr_fit),
        "train_feat_mean": tr_fit.mean(axis=1),
    }


def build_models(root, cfg):
    return [build_machine_model(root, n, cfg) for n in machines_list(cfg, root)]


# ---------- core runners ----------

def _macro(models, method, cfg, seed):
    per = [run_closed_loop(mm, method, cfg, rng_for(seed * 100003 + mi * 101 + 13))
           for mi, mm in enumerate(models)]
    return mean_dict(per)


def run_methods(models, methods, cfg, seeds):
    out = {name: [] for name in methods}
    for s in seeds:
        for name, spec in methods.items():
            out[name].append(_macro(models, spec, cfg, s))
    return out


# ---------- experiments ----------

def experiment_main(models, cfg, logger=None):
    """Per-machine means over seeds; Wilcoxon paired ACROSS the 28 machines."""
    seeds = list(range(cfg["n_seeds"]))
    methods = {k: METHODS[k] for k in METHOD_ORDER}
    permach = {k: [] for k in methods}
    for mi, mm in enumerate(models):
        for k, spec in methods.items():
            ms = [run_closed_loop(mm, spec, cfg, rng_for(s * 100003 + mi * 101 + 13))
                  for s in seeds]
            permach[k].append(mean_dict(ms))
    full_av = np.array([d["availability"] for d in permach["avail_dhi"]])
    rows, pvals = [], {}
    for k in METHOD_ORDER:
        arrs = {key: np.array([d[key] for d in permach[k]])
                for key in KEYS if key in permach[k][0]}
        row = {"method": METHODS[k]["label"]}
        for key, v in arrs.items():
            row[key + "_mean"] = float(v.mean())
            row[key + "_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        if k != "avail_dhi":
            pvals[k] = wilcoxon_test(full_av, arrs["availability"])["p"]
        row["n_machines"] = len(models)
        rows.append(row)
    adj = holm(pvals)
    for r in rows:
        key = next(kk for kk in METHOD_ORDER if METHODS[kk]["label"] == r["method"])
        r["wilcoxon_p_vs_full_holm"] = adj.get(key, np.nan)
    return pd.DataFrame(rows), permach


def experiment_ablation(models, cfg):
    seeds = list(range(cfg["n_seeds"]))
    res = run_methods(models, ABLATIONS, cfg, seeds)
    full = agg_seeds(res["full"])
    rows = []
    for k in ABLATION_ORDER:
        agg = agg_seeds(res[k])
        rows.append({
            "variant": k,
            "availability_mean": agg["availability_mean"],
            "availability_std": agg["availability_std"],
            "cost_mean": agg["cost_mean"],
            "delta_availability_vs_full": agg["availability_mean"] - full["availability_mean"],
            "delta_cost_vs_full": agg["cost_mean"] - full["cost_mean"],
        })
    return pd.DataFrame(rows)


def experiment_sensitivity(models, cfg, base_update):
    """Sweep drift_rate and lead time; compare full vs F1-optimal."""
    from src.utils.config import deep_update
    seeds = list(range(min(cfg["n_seeds"], 4)))
    methods = {"full": ABLATIONS["full"], "f1_optimal": METHODS["f1_optimal"]}
    out = {"drift": [], "lead": []}
    for dr in [0.0, 0.1, 0.2, 0.3]:
        c = deep_update(cfg, {"simulator": {"drift_rate": dr}})
        r = run_methods(models, methods, c, seeds)
        for name in methods:
            a = np.array([r[name][s]["availability"] for s in range(len(seeds))])
            out["drift"].append({"drift_rate": dr, "method": name,
                                 "availability_mean": float(a.mean()),
                                 "availability_std": float(a.std(ddof=1) if len(a) > 1 else 0)})
    for tl in [150.0, 300.0, 600.0]:
        c = deep_update(cfg, {"simulator": {"T_lead_mean_s": tl}})
        r = run_methods(models, methods, c, seeds)
        for name in methods:
            a = np.array([r[name][s]["availability"] for s in range(len(seeds))])
            out["lead"].append({"T_lead_mean_s": tl, "method": name,
                                "availability_mean": float(a.mean()),
                                "availability_std": float(a.std(ddof=1) if len(a) > 1 else 0)})
    return pd.DataFrame(out["drift"]), pd.DataFrame(out["lead"])


def experiment_stress(root, cfg):
    """Noise, missingness, and cross-operating-condition generalization."""
    seeds = list(range(min(cfg["n_seeds"], 3)))
    names = machines_list(cfg, root)
    methods = {"full": ABLATIONS["full"], "f1_optimal": METHODS["f1_optimal"]}
    rows = []

    def eval_models(models, tag):
        r = run_methods(models, methods, cfg, seeds)
        for name in methods:
            a = np.array([r[name][s]["availability"] for s in range(len(seeds))])
            rows.append({"condition": tag, "method": name,
                         "availability_mean": float(a.mean()),
                         "availability_std": float(a.std(ddof=1) if len(a) > 1 else 0)})

    base = [build_machine_model(root, n, cfg) for n in names]
    eval_models(base, "clean")
    eval_models([build_machine_model(root, n, cfg, noise_sigma=0.5) for n in names], "noise_0.5")
    eval_models([build_machine_model(root, n, cfg, missing_frac=0.05) for n in names], "missing_0.05")
    # cross-condition: train on group-1 machine, test on group-2 machine (same index)
    cross = []
    for n in names:
        parts = n.split("-")
        if parts[1] == "1":
            tn = f"machine-2-{parts[2]}"
            try:
                cross.append(build_machine_model(root, n, cfg, test_name=tn))
            except Exception:
                pass
    if cross:
        eval_models(cross, "cross_condition")
    return pd.DataFrame(rows)


def experiment_gap(root, cfg):
    """Representative A(tau) vs F1(tau) curve + gap distribution across machines."""
    names = machines_list(cfg, root)
    rng = rng_for(7)
    rep = build_machine_model(root, names[0], cfg)
    scores = rep["detector0"].score(rep["features_test"])
    events = label_events(rep["labels"])
    grid = threshold_grid(rep["train_scores0"], cfg["detector"]["threshold_grid"])
    stats = [detector_stats_at(scores, rep["labels"], t, events,
                               cfg["data"]["cadence_seconds"]) for t in grid]
    curve = sm.sif_curve(stats, cfg["simulator"], cfg["cost"], rng)
    i_f1 = sm.tau_index_argmax_f1(curve); i_A = sm.tau_index_argmax_A(curve)
    gaps = []
    for n in names:
        mm = build_machine_model(root, n, cfg)
        sc = mm["detector0"].score(mm["features_test"])
        ev = label_events(mm["labels"])
        g = threshold_grid(mm["train_scores0"], cfg["detector"]["threshold_grid"])
        st = [detector_stats_at(sc, mm["labels"], t, ev, cfg["data"]["cadence_seconds"]) for t in g]
        c = sm.sif_curve(st, cfg["simulator"], cfg["cost"], rng)
        gaps.append(sm.accuracy_availability_gap(c))
    return {"grid": grid, "curve": curve, "i_f1": i_f1, "i_A": i_A,
            "rep_name": names[0], "gap_mean": float(np.mean(gaps)),
            "gap_std": float(np.std(gaps, ddof=1)), "gaps": gaps}

"""Discrete-event closed-loop simulator over an SMD machine stream (Section IV-D).

Window by window: apply drift, (optionally) retrain the detector when the DHI
signals it, (optionally) re-select the threshold, then measure TRUE closed-loop
availability with the full reliability physics. A method's objective may be blind
to latency or spurious actuation (ablations); the measurement never is.
"""
from __future__ import annotations
import numpy as np

from src.algorithms.detector import (fit_detector, label_events, threshold_grid,
                                      detector_stats_at)
from src.algorithms import sif_model as sm
from src.algorithms import dhi as dhimod


def apply_drift(X, rate, frac, rng):
    if rate <= 0:
        return X
    scale = 1.0 + rate * frac
    noise = rng.normal(0.0, rate * frac, size=X.shape) * (np.std(X, axis=0) + 1e-9)
    return X * scale + noise


def _select_tau(curve, grid, method, cfgx, train_scores):
    rule = method["rule"]
    if rule == "quantile":
        return float(np.quantile(train_scores, method.get("quantile", 0.90)))
    if rule == "f1":
        return float(grid[int(np.nanargmax(curve["F1"]))])
    if rule == "cost":
        c = cfgx["cost"]; w_fn = c.get("w_fn", 10.0); w_fp = c.get("w_fp", 1.0)
        obj = w_fn * (1.0 - curve["recall"]) + w_fp * curve["p_fp"]
        return float(grid[int(np.nanargmin(obj))])
    if rule == "availability":
        return float(grid[sm.tau_index_min_J_pfd(curve, cfgx["reliability"]["pfd_target"])])
    raise ValueError(rule)


def run_closed_loop(mm, method, cfg, rng):
    sim = dict(cfg["simulator"]); cost = cfg["cost"]
    cadence = cfg["data"]["cadence_seconds"]
    n_windows = cfg["dhi"]["n_windows"]
    det_k = cfg["detector"]["n_components"]
    n_grid = cfg["detector"]["threshold_grid"]
    cfgx = {"cost": cost, "reliability": cfg["reliability"]}

    mL = method.get("ignore_latency", False)
    mS = method.get("ignore_spurious_obj", False)
    retrain_mode = method.get("retrain_mode", "dhi" if method.get("retrain") else "none")
    fixed_every = max(1, round(n_windows / 3.0))

    X = mm["features_test"]; labels = mm["labels"]
    T = X.shape[0]
    bounds = np.linspace(0, T, n_windows + 1).astype(int)
    detector = mm["detector0"]; train_scores = mm["train_scores0"]
    ref_scores = mm["train_scores0"]; ref_feat = mm["train_feat_mean"]

    grid = threshold_grid(train_scores, n_grid)
    tau = None; frozen = False; dhi_hist = []
    tot_t = tot_down = tot_cost = 0.0
    pfd_list, str_list, f1_list, retrains = [], [], [], 0

    for w in range(n_windows):
        a, b = bounds[w], bounds[w + 1]
        if b <= a:
            continue
        frac = 0.5 * (a + b) / max(T, 1)
        Xw = apply_drift(X[a:b], sim["drift_rate"], frac, rng)
        yw = labels[a:b]; events_w = label_events(yw)
        scores_w = detector.score(Xw)

        dh = dhimod.compute_dhi(ref_scores, scores_w, ref_feat,
                                Xw.mean(axis=1), cfg["dhi"]["psi_bins"])
        dhi_hist.append(dh["dhi"])

        do_retrain = False
        if retrain_mode == "dhi":
            do_retrain = dhimod.should_retrain(
                dhi_hist, cfg["dhi"]["retrain_dhi_threshold"],
                cfg["dhi"]["rul_horizon_windows"])
        elif retrain_mode == "fixed":
            do_retrain = (w > 0 and w % fixed_every == 0)
        if do_retrain:
            detector = fit_detector(Xw, det_k)
            train_scores = detector.score(Xw)
            ref_scores = train_scores; ref_feat = Xw.mean(axis=1)
            grid = threshold_grid(train_scores, n_grid)
            scores_w = detector.score(Xw); dhi_hist = [0.0]
            retrains += 1; frozen = False

        if (tau is None) or method["adaptive_tau"] or (not frozen):
            stats_all = [detector_stats_at(scores_w, yw, t, events_w, cadence) for t in grid]
            sel = sm.sif_curve(stats_all, sim, cost, rng,
                               ignore_latency=mL, ignore_spurious=mS)
            tau = _select_tau(sel, grid, method, cfgx, train_scores)
            if not method["adaptive_tau"]:
                frozen = True

        st = detector_stats_at(scores_w, yw, tau, events_w, cadence)
        if method.get("reactive") and st["latencies_s"].size:
            st = dict(st); st["latencies_s"] = st["latencies_s"] + sim["T_act_mean_s"]
        pt = sm.sif_curve([st], sim, cost, rng)            # TRUE physics for measurement
        u = float(pt["U"][0])
        win_h = (b - a) * cadence / 3600.0
        tot_t += win_h; tot_down += u * win_h
        tot_cost += sm.risk_J(u, st["mu_fp_per_h"], cost) * win_h
        pfd_list.append(float(pt["PFD"][0])); str_list.append(st["mu_fp_per_h"])
        f1_list.append(st["f1"])

    A = 1.0 - tot_down / max(tot_t, 1e-9)
    return {
        "availability": A,
        "annual_downtime_h": (tot_down / max(tot_t, 1e-9)) * 8760.0,
        "pfd": float(np.mean(pfd_list)), "str_per_h": float(np.mean(str_list)),
        "cost": float(tot_cost), "f1": float(np.mean(f1_list)), "retrains": retrains,
    }

"""Orchestrate all experiments; write tables, figures, logs, and a summary."""
from __future__ import annotations
import os, sys, json, time, argparse, platform
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from src.utils.config import load_config, deep_update
from src.utils.logutil import get_logger
from src import pipeline as P
from src.visualization import figures as F

TBL = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")
LOG = os.path.join(ROOT, "results", "logs")


def prep_cfg(config_path, smd_root, quick=False):
    cfg = load_config(config_path)
    cfg["data"]["smd_root"] = smd_root
    cfg["data"].setdefault("max_train_len", 8000)
    cfg["data"].setdefault("max_test_len", 8000)
    if quick:
        cfg = deep_update(cfg, {"n_seeds": 1, "detector": {"threshold_grid": 12},
                                "dhi": {"n_windows": 5},
                                "data": {"machines": ["machine-1-1", "machine-1-2"],
                                         "max_train_len": 3000, "max_test_len": 3000}})
    return cfg


def _subset(root, cfg, n=None, group1=False):
    allm = P.machines_list({"data": {"machines": "all"}}, root)
    if group1:
        return [m for m in allm if m.split("-")[1] == "1"]
    return allm if n is None else allm[:n]


def do_main(cfg, logger):
    t = time.time()
    models = P.build_models(cfg["data"]["smd_root"], cfg)
    df, res = P.experiment_main(models, cfg, logger)
    df.to_csv(os.path.join(TBL, "main_comparison.csv"), index=False)
    F.fig_main_availability(df["method"].tolist(),
                            df["availability_mean"].values, df["availability_std"].values,
                            os.path.join(FIG, "fig_main_availability"))
    logger.info(f"main done in {time.time()-t:.1f}s, {len(models)} machines")
    return df, time.time() - t


def do_gap(cfg, logger):
    t = time.time()
    g = P.experiment_gap(cfg["data"]["smd_root"], cfg)
    F.fig_gap(g["grid"], g["curve"]["A"], g["curve"]["F1"], g["i_f1"], g["i_A"],
              os.path.join(FIG, "fig_gap"))
    pd.DataFrame([{"rep_machine": g["rep_name"], "gap_mean": g["gap_mean"],
                   "gap_std": g["gap_std"],
                   "A_at_tauA": float(g["curve"]["A"][g["i_A"]]),
                   "A_at_tauF1": float(g["curve"]["A"][g["i_f1"]]),
                   "F1_max": float(np.nanmax(g["curve"]["F1"]))}]
                 ).to_csv(os.path.join(TBL, "gap_summary.csv"), index=False)
    logger.info(f"gap done in {time.time()-t:.1f}s, mean gap={g['gap_mean']:.4f}")
    return g, time.time() - t


def do_ablation(cfg, logger):
    t = time.time()
    c = deep_update(cfg, {"data": {"machines": _subset(cfg["data"]["smd_root"], cfg, 12)}})
    models = P.build_models(c["data"]["smd_root"], c)
    df = P.experiment_ablation(models, c)
    df.to_csv(os.path.join(TBL, "ablation.csv"), index=False)
    F.fig_ablation(df["variant"].tolist(), df["delta_availability_vs_full"].values,
                   os.path.join(FIG, "fig_ablation"))
    logger.info(f"ablation done in {time.time()-t:.1f}s")
    return df, time.time() - t


def do_sensitivity(cfg, logger):
    t = time.time()
    c = deep_update(cfg, {"data": {"machines": _subset(cfg["data"]["smd_root"], cfg, 8)}})
    models = P.build_models(c["data"]["smd_root"], c)
    df_dr, df_lead = P.experiment_sensitivity(models, c, None)
    df_dr.to_csv(os.path.join(TBL, "sensitivity_drift.csv"), index=False)
    df_lead.to_csv(os.path.join(TBL, "sensitivity_lead.csv"), index=False)
    for df, xcol, xlab, fname, title in [
        (df_dr, "drift_rate", "Drift rate", "fig_sensitivity_drift", "Availability vs drift rate"),
        (df_lead, "T_lead_mean_s", "Mean lead time (s)", "fig_sensitivity_lead", "Availability vs lead time")]:
        xs = sorted(df[xcol].unique())
        series = {}
        for name in df["method"].unique():
            sub = df[df["method"] == name].sort_values(xcol)
            series[name] = (sub["availability_mean"].values, sub["availability_std"].values)
        F.fig_sensitivity(xs, series, xlab, os.path.join(FIG, fname), title)
    logger.info(f"sensitivity done in {time.time()-t:.1f}s")
    return df_dr, df_lead, time.time() - t


def do_stress(cfg, logger):
    t = time.time()
    c = deep_update(cfg, {"data": {"machines": _subset(cfg["data"]["smd_root"], cfg, group1=True)}})
    df = P.experiment_stress(c["data"]["smd_root"], c)
    df.to_csv(os.path.join(TBL, "stress.csv"), index=False)
    logger.info(f"stress done in {time.time()-t:.1f}s")
    return df, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "base.yaml"))
    ap.add_argument("--smd-root", required=True)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    for d in (TBL, FIG, LOG):
        os.makedirs(d, exist_ok=True)
    logger = get_logger("run_all", os.path.join(LOG, "run_all.log"))
    cfg = prep_cfg(args.config, args.smd_root, args.quick)
    logger.info(f"config: seeds={cfg['n_seeds']} grid={cfg['detector']['threshold_grid']} "
                f"windows={cfg['dhi']['n_windows']} drift={cfg['simulator']['drift_rate']}")
    t0 = time.time(); times = {}
    df_main, times["main"] = do_main(cfg, logger)
    g, times["gap"] = do_gap(cfg, logger)
    df_ab, times["ablation"] = do_ablation(cfg, logger)
    df_dr, df_lead, times["sensitivity"] = do_sensitivity(cfg, logger)
    df_st, times["stress"] = do_stress(cfg, logger)
    summary = {
        "total_seconds": time.time() - t0, "per_experiment_seconds": times,
        "n_machines_main": len(P.machines_list(cfg, cfg["data"]["smd_root"])),
        "config": {"n_seeds": cfg["n_seeds"], "threshold_grid": cfg["detector"]["threshold_grid"],
                   "n_windows": cfg["dhi"]["n_windows"], "simulator": cfg["simulator"],
                   "cost": cfg["cost"], "reliability": cfg["reliability"],
                   "max_test_len": cfg["data"]["max_test_len"]},
        "gap_mean": g["gap_mean"], "gap_std": g["gap_std"],
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__},
    }
    with open(os.path.join(ROOT, "results", "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"ALL DONE in {summary['total_seconds']:.1f}s")
    print("\n=== MAIN COMPARISON ===")
    print(df_main.to_string(index=False))
    print(f"\nAccuracy-availability gap (mean over machines): {g['gap_mean']:.4f} "
          f"(SD {g['gap_std']:.4f})")


if __name__ == "__main__":
    main()

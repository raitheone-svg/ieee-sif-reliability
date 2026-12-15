"""Entry point: run the sensitivity experiment only."""
import os, sys, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from experiments.run_all import prep_cfg, do_sensitivity, TBL, FIG, LOG
from src.utils.logutil import get_logger

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "base.yaml"))
    ap.add_argument("--smd-root", required=True)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    for d in (TBL, FIG, LOG):
        os.makedirs(d, exist_ok=True)
    cfg = prep_cfg(a.config, a.smd_root, a.quick)
    do_sensitivity(cfg, get_logger("run_sensitivity", os.path.join(LOG, "run_sensitivity.log")))

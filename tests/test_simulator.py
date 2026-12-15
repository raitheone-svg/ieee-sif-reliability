import numpy as np
from src.algorithms import detector as det
from src.algorithms.simulator import run_closed_loop
from src.algorithms.baselines import METHODS, ABLATIONS

CFG = {
    "data": {"cadence_seconds": 60},
    "detector": {"n_components": 3, "threshold_grid": 15},
    "simulator": dict(lam_d_per_hour=0.5, T_lead_mean_s=300, T_lead_cv=0.3,
                      T_act_mean_s=120, T_act_cv=0.3, D_out_hours=0.25,
                      q_osc=0.1, D_sp_hours=0.01, drift_rate=0.1),
    "cost": {"C_out": 1000.0, "C_sp": 1.0},
    "reliability": {"pfd_target": 0.01},
    "dhi": {"n_windows": 5, "psi_bins": 10, "retrain_dhi_threshold": 0.3,
            "rul_horizon_windows": 2},
}


def _mm():
    rng = np.random.default_rng(0)
    train = rng.normal(0, 1, (600, 6))
    test = np.vstack([rng.normal(0, 1, (400, 6)), rng.normal(4, 1, (80, 6))])
    labels = np.r_[np.zeros(400), np.ones(80)].astype(int)
    d = det.fit_detector(train, 3)
    return {"name": "syn", "features_test": test, "labels": labels,
            "detector0": d, "train_scores0": d.score(train),
            "train_feat_mean": train.mean(axis=1)}


def test_availability_in_range_and_deterministic():
    mm = _mm()
    r1 = run_closed_loop(mm, METHODS["avail_dhi"], CFG, np.random.default_rng(1))
    r2 = run_closed_loop(mm, METHODS["avail_dhi"], CFG, np.random.default_rng(1))
    assert 0.0 <= r1["availability"] <= 1.0
    assert abs(r1["availability"] - r2["availability"]) < 1e-9     # seeded determinism


def test_run_to_failure_not_better_than_full_under_drift():
    mm = _mm()
    full = run_closed_loop(mm, ABLATIONS["full"], CFG, np.random.default_rng(2))
    rtf = run_closed_loop(mm, ABLATIONS["run_to_failure"], CFG, np.random.default_rng(2))
    assert full["retrains"] >= rtf["retrains"]

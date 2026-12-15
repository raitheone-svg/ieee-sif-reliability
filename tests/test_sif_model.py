import numpy as np
from src.algorithms import sif_model as sm

SIM = dict(lam_d_per_hour=0.5, T_lead_mean_s=300, T_lead_cv=0.3,
           T_act_mean_s=120, T_act_cv=0.3, D_out_hours=0.25,
           q_osc=0.1, D_sp_hours=0.01, drift_rate=0.0)
COST = dict(C_out=1000.0, C_sp=1.0)


def test_pfd_reduces_to_pfn_when_timely():
    assert abs(sm.pfd(0.2, 1.0) - 0.2) < 1e-12


def test_pfd_monotone_in_pfn():
    assert sm.pfd(0.1, 0.9) < sm.pfd(0.4, 0.9)


def test_timeliness_bounds():
    rng = np.random.default_rng(0)
    r = sm.timeliness_R(np.array([60.0, 120.0]), SIM, rng)
    assert 0.0 <= r <= 1.0
    assert sm.timeliness_R(np.array([]), SIM, rng) == 0.0


def test_unavailability_bounds_and_spurious_toggle():
    a, u = sm.unavailability(0.3, 20.0, SIM)
    assert 0.0 <= u <= 1.0 and abs(a + u - 1.0) < 1e-9
    _, u0 = sm.unavailability(0.3, 20.0, SIM, ignore_spurious=True)
    assert u0 <= u


def test_gap_nonneg_on_curve():
    stats = [dict(tau=t, p_fn_event=max(0, 1 - t / 10), p_fp=max(0, 1 - t / 10),
                  mu_fp_per_h=50 * max(0, 1 - t / 10), recall=min(1, t / 10),
                  f1=1 - abs(t - 5) / 5, latencies_s=np.array([60.0]))
             for t in range(1, 11)]
    rng = np.random.default_rng(1)
    c = sm.sif_curve(stats, SIM, COST, rng)
    assert sm.accuracy_availability_gap(c) >= -1e-9

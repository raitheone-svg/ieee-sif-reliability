"""Analytical safety-instrumented-function reliability model (Section III).

Supports ablation flags so that a method's *objective* can be made blind to the
latency term or the spurious-actuation channel while true availability is still
measured with the full physics.
"""
from __future__ import annotations
import numpy as np


def _lognormal(mean, cv, size, rng):
    cv = max(cv, 1e-6)
    sigma2 = np.log(1.0 + cv ** 2)
    mu = np.log(max(mean, 1e-9)) - 0.5 * sigma2
    return rng.lognormal(mean=mu, sigma=np.sqrt(sigma2), size=size)


def timeliness_R(latencies_s, sim, rng, n: int = 4000) -> float:
    if latencies_s is None or len(latencies_s) == 0:
        return 0.0
    L = rng.choice(latencies_s, size=n, replace=True)
    T_act = _lognormal(sim["T_act_mean_s"], sim["T_act_cv"], n, rng)
    T_lead = _lognormal(sim["T_lead_mean_s"], sim["T_lead_cv"], n, rng)
    return float(np.mean((L + T_act) <= T_lead))


def pfd(p_fn_event, R):
    return float(1.0 - (1.0 - p_fn_event) * R)


def unavailability(pfd_val, mu_fp_per_h, sim, ignore_spurious: bool = False):
    spur = 0.0 if ignore_spurious else mu_fp_per_h * sim["q_osc"] * sim["D_sp_hours"]
    U = sim["lam_d_per_hour"] * pfd_val * sim["D_out_hours"] + spur
    U = float(min(max(U, 0.0), 1.0))
    return 1.0 - U, U


def risk_J(U, mu_fp_per_h, cost):
    return float(cost["C_out"] * U + cost["C_sp"] * mu_fp_per_h)


def sif_curve(stats_list, sim, cost, rng, ignore_latency=False, ignore_spurious=False):
    tau, A, U, J, PFD, STR, F1, R, recall, p_fp = ([] for _ in range(10))
    for s in stats_list:
        r = 1.0 if ignore_latency else timeliness_R(s["latencies_s"], sim, rng)
        pf = pfd(s["p_fn_event"], r)
        a, u = unavailability(pf, s["mu_fp_per_h"], sim, ignore_spurious)
        tau.append(s["tau"]); A.append(a); U.append(u)
        J.append(risk_J(u, s["mu_fp_per_h"], cost))
        PFD.append(pf); STR.append(s["mu_fp_per_h"]); F1.append(s["f1"]); R.append(r)
        recall.append(s["recall"]); p_fp.append(s["p_fp"])
    return {k: np.array(v) for k, v in dict(
        tau=tau, A=A, U=U, J=J, PFD=PFD, STR=STR, F1=F1, R=R,
        recall=recall, p_fp=p_fp).items()}


def tau_index_argmax_f1(curve):
    return int(np.nanargmax(curve["F1"]))


def tau_index_argmax_A(curve):
    return int(np.nanargmax(curve["A"]))


def tau_index_min_J_pfd(curve, pfd_target):
    feasible = np.where(curve["PFD"] <= pfd_target)[0]
    pool = feasible if feasible.size else np.arange(len(curve["J"]))
    return int(pool[np.nanargmin(curve["J"][pool])])


def accuracy_availability_gap(curve):
    return float(curve["A"][tau_index_argmax_A(curve)]
                 - curve["A"][tau_index_argmax_f1(curve)])

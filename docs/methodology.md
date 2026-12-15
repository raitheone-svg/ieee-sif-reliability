# Methodology

The predictive autoscaler is modeled as a safety-instrumented function (SIF).

## Demands and the two failure channels
A *demand* is an incipient condition (an SMD anomaly event) that needs a protective
scale-out completed within a lead time `T_lead`. The SIF can fail in two ways:
- **Failure on demand** — the detector misses the event (false negative) or detects it
  too late (`L_d + T_act > T_lead`). Probability of failure on demand:
  `PFD = p_fn + (1 - p_fn) * P(L_d + T_act > T_lead) = 1 - (1 - p_fn) * R`,
  where `R` is timeliness. `p_fn` and the detection-latency distribution `L_d` are
  measured from the real detector scores and SMD labels; `T_lead`, `T_act` are sampled.
- **Spurious actuation** — a false positive triggers an unnecessary scale action at rate
  `mu_fp`, which with probability `q_osc` causes a disruptive transient.

## End-to-end availability and risk
`U = lam_d * PFD * D_out + mu_fp * q_osc * D_sp`, `A = 1 - U`,
`J = C_out * U + C_sp * mu_fp`. The operating point minimizes `J` subject to
`PFD <= PFD_target` (the SIL-style constraint).

## Accuracy-availability gap
`tau_F1 = argmax F1`, `tau_A = argmax A`. The gap `A(tau_A) - A(tau_F1) >= 0` is
generally positive because F1 is computed open-loop and weights precision and recall
equally, ignoring the cost asymmetry and the lead-time race the loop imposes.

## Drift, DHI, and RUL
Drift is a covariate shift growing across the stream. The label-free Detector Health
Index combines population stability (PSI), Jensen-Shannon divergence of the score
distribution, and conformal nonconformity. A Wiener first-passage model gives a
remaining-useful-life estimate; retraining is triggered when the DHI-implied RUL falls
below a horizon or the DHI crosses a threshold. See `src/algorithms/` for the code that
implements each equation.

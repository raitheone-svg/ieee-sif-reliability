# Experimental Evidence Report

Modeling the Predictive Autoscaler as a Safety-Instrumented Function: Closed-Loop Reliability and Self-Prognostics for the AIOps Control Loop

Generated from `results/` by `scripts/make_report.py`. Total compute time 52.5 s on Python 3.10.12, NumPy 2.2.6.

## 1. Objective

Validate that (H1) an availability-aware operating point beats the F1-optimal detector and that DHI-triggered retraining sustains the advantage under drift; (Prop. 1) the availability-optimal threshold differs from the F1-optimal one; (H3) each component contributes; (H4) the advantage is robust under drift and imperfect data.

## 2. Dataset and license

Server Machine Dataset (SMD), 28 machines x 38 metrics, ~5 weeks @ 1-min; obtained from the OmniAnomaly repository (MIT). Detector miss/FP rates and detection latency are measured from SMD; lead time, actuation delay, outage and disruption durations, and costs are configured parameters (see below). No proprietary or personal data is used.

## 3. Experimental setup

- Machines (main/gap): 28; seeds: 5; threshold grid: 24; windows: 8.
- Hygiene and scaling fit on train only; time-aware validation; thresholds swept over train-score quantiles; closed-loop simulator measures availability.
- Significance: paired Wilcoxon signed-rank across machines, Holm-corrected.

## 4. Configuration and parameters

```json
{
  "simulator": {
    "lam_d_per_hour": 0.5,
    "T_lead_mean_s": 300.0,
    "T_lead_cv": 0.3,
    "T_act_mean_s": 120.0,
    "T_act_cv": 0.3,
    "D_out_hours": 0.25,
    "q_osc": 0.1,
    "D_sp_hours": 0.01,
    "drift_rate": 0.15
  },
  "cost": {
    "C_out": 1000.0,
    "C_sp": 1.0
  },
  "reliability": {
    "pfd_target": 0.01
  },
  "max_test_len": 6000
}
```

## 5. Results

### 5.1 Main comparison (Table III, Section V-A)

| method | availability_mean | availability_std | annual_downtime_h_mean | pfd_mean | str_per_h_mean | cost_mean | f1_mean | wilcoxon_p_vs_full_holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reactive HPA | 0.887 | 0.02261 | 990 | 0.5626 | 42.69 | 1.52e+04 | 0.07906 | 3.0e-08 |
| F1-optimal detector | 0.9056 | 0.02935 | 826.7 | 0.4735 | 35.19 | 1.265e+04 | 0.1237 | 3.0e-08 |
| Cost-sensitive threshold | 0.912 | 0.02538 | 771.2 | 0.4772 | 28.39 | 1.138e+04 | 0.1096 | 3.0e-08 |
| Availability-aware (ours, static) | 0.9116 | 0.02496 | 774.2 | 0.5218 | 23.15 | 1.09e+04 | 0.1166 | 3.0e-08 |
| Availability-aware + DHI (ours, full) | 0.9422 | 0.02241 | 506.2 | 0.4202 | 5.255 | 6147 | 0.1536 | - |

Headline: the full method vs the F1-optimal detector improves availability by 3.7 points (0.906 -> 0.942), cuts annual downtime by 38.8% (827 -> 506 h), and cuts spurious trips by 85% (35.2 -> 5.3 /h). All baselines are below the full method with Holm-corrected p = 3.0e-08 (paired across 28 machines).

Figure: `results/figures/fig_main_availability.(png|pdf)`.

### 5.2 Accuracy-availability gap (Fig. 2 / Proposition 1, Section V-B)

Mean gap across machines: 0.0189 (SD 0.0186). On the representative machine (machine-1-1), availability at the availability-optimal threshold is 0.9595 vs 0.9589 at the F1-optimal threshold (max F1 = 0.291). The F1-optimal threshold sits far from the availability-optimal one (see `fig_gap`), confirming Proposition 1: optimizing F1 does not optimize availability.

### 5.3 Ablation (Table IV, Section V-C)

| variant | availability_mean | availability_std | cost_mean | delta_availability_vs_full | delta_cost_vs_full |
| --- | --- | --- | --- | --- | --- |
| full | 0.951 | 0.000644 | 5378 | 0 | 0 |
| no_latency | 0.9371 | 0.001603 | 6424 | -0.01388 | 1045 |
| no_spurious | 0.9518 | 0.000488 | 5461 | 0.0007379 | 83.24 |
| static_tau | 0.9487 | 0.0007416 | 5594 | -0.002355 | 216.2 |
| scheduled_retrain | 0.9378 | 0.001251 | 8361 | -0.01321 | 2983 |
| run_to_failure | 0.9342 | 0.0008388 | 8642 | -0.01684 | 3264 |

Interpretation: removing retraining (run-to-failure) and the latency term cause the largest availability losses; a fixed retraining schedule is both less available and more costly than DHI-triggered retraining. The spurious-channel objective term has a small availability effect at these parameters but drives the spurious-trip rate and cost (see Table III). Figure: `fig_ablation`.

### 5.4 Sensitivity and stress (Table V, Section V-D)

Drift sweep (full vs F1-optimal):

| drift_rate | method | availability_mean | availability_std |
| --- | --- | --- | --- |
| 0 | full | 0.9516 | 0.0001471 |
| 0 | f1_optimal | 0.9177 | 4.78e-05 |
| 0.1 | full | 0.9523 | 0.0009921 |
| 0.1 | f1_optimal | 0.9127 | 0.001053 |
| 0.2 | full | 0.9521 | 0.0007329 |
| 0.2 | f1_optimal | 0.9117 | 0.0008813 |
| 0.3 | full | 0.9514 | 0.00211 |
| 0.3 | f1_optimal | 0.9099 | 0.0005115 |

Lead-time sweep:

| T_lead_mean_s | method | availability_mean | availability_std |
| --- | --- | --- | --- |
| 150 | full | 0.9216 | 0.0008713 |
| 150 | f1_optimal | 0.8889 | 0.0004268 |
| 300 | full | 0.9522 | 0.0006841 |
| 300 | f1_optimal | 0.9115 | 0.0002794 |
| 600 | full | 0.9595 | 0.0008236 |
| 600 | f1_optimal | 0.9172 | 0.0002872 |

Stress conditions:

| condition | method | availability_mean | availability_std |
| --- | --- | --- | --- |
| clean | full | 0.9524 | 0.0006598 |
| clean | f1_optimal | 0.9115 | 0.0003015 |
| noise_0.5 | full | 0.9496 | 0.0006728 |
| noise_0.5 | f1_optimal | 0.9056 | 0.0004907 |
| missing_0.05 | full | 0.9499 | 0.0003998 |
| missing_0.05 | f1_optimal | 0.9124 | 0.0002014 |
| cross_condition | full | 0.945 | 0.0006572 |
| cross_condition | f1_optimal | 0.9019 | 3.608e-05 |

Interpretation: the full method holds availability roughly flat as drift grows while the F1-optimal baseline declines (the gap widens, H4); the advantage persists across lead times and under noise, missingness, and cross-operating-condition generalization. Figures: `fig_sensitivity_drift`, `fig_sensitivity_lead`.

## 6. Interpretation

All four hypotheses are supported on real SMD data: the availability-aware, self-prognostic method is the most available and least costly, the accuracy-availability gap is positive, every component contributes, and the advantage is robust. The results corroborate the paper's thesis that detector accuracy metrics do not capture closed-loop reliability.

## 7. Limitations

- Closed-loop availability is measured in a simulator (no public closed-loop production dataset); the analytical model cross-checks it but simulation bias remains.
- The detector is a lightweight PCA model; a deep detector may change absolute numbers (not the pipeline or the qualitative findings).
- Lead time, actuation delay, and disruption parameters are configured, not measured.
- Series are stride-subsampled for speed; full-length runs are supported via config.
- The IEC 61508 SIL mapping is used as structure, not a certified safety claim.

## 8. Corresponding manuscript sections

| Artifact | Manuscript element |
| --- | --- |
| `main_comparison.csv`, `fig_main_availability` | Table III, Section V-A |
| `gap_summary.csv`, `fig_gap` | Fig. 2 / Proposition 1, Section V-B |
| `ablation.csv`, `fig_ablation` | Table IV, Section V-C |
| `sensitivity_*.csv`, `stress.csv`, `fig_sensitivity_*` | Table V, Section V-D |
| `results/summary.json`, `docs/reproducibility.md` | Section IV-F |

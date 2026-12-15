# Experimental Design

Every claim maps to an experiment, a metric, and an artifact.

| Hypothesis | Experiment | Metric | Artifact |
| --- | --- | --- | --- |
| H1: availability-aware beats F1-optimal; DHI sustains it under drift | main | availability, downtime, STR, cost | `main_comparison.csv`, `fig_main_availability` |
| Proposition 1: tau_A != tau_F1 (gap > 0) | gap | accuracy-availability gap | `gap_summary.csv`, `fig_gap` |
| H3: each component contributes | ablation | delta availability / cost | `ablation.csv`, `fig_ablation` |
| H2/H4: advantage widens under drift and tighter lead time | sensitivity | availability vs drift, lead | `sensitivity_*.csv`, `fig_sensitivity_*` |
| H4: robust under imperfect data | stress | availability under noise/missing/cross-condition | `stress.csv` |

## Protocol
1. Hygiene (forward-fill, drop constant columns) and standardization are fit on train only.
2. A time-aware validation tail is used; no future data informs a past decision.
3. The detector is fit on train; thresholds are swept over train-score quantiles.
4. The closed-loop simulator replays real (optionally drifted) detector decisions window
   by window, retraining when the DHI signals it, and measures true availability.
5. Multi-seed runs (default 5) give mean +/- SD; the paired Wilcoxon signed-rank test is
   computed **across the 28 machines**, Holm-corrected for multiple baselines.

## Baselines
Reactive HPA, F1-optimal detector, cost-sensitive threshold, availability-aware (static),
and the full availability-aware + DHI method. See `src/algorithms/baselines.py`.

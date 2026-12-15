# Reliability of the Predictive-Autoscaling / AIOps Control Loop (SIF framework)

Reference implementation and reproducible experiments for the manuscript
*"Modeling the Predictive Autoscaler as a Safety-Instrumented Function:
Closed-Loop Reliability and Self-Prognostics for the AIOps Control Loop"*
(prepared for *IEEE Transactions on Reliability*).

The code models a predictive autoscaler / anomaly detector as a safety-instrumented
function (SIF), computes its probability of failure on demand (PFD), spurious-trip
rate (STR), and end-to-end availability, and evaluates a label-free Detector Health
Index (DHI) with condition-based retraining — all in a closed-loop simulator driven
by the real **Server Machine Dataset (SMD)**.

## What is implemented
- **PCA reconstruction detector** fit on real SMD data (`src/algorithms/detector.py`).
  Lightweight by design so the whole pipeline runs in under a minute; a heavier
  detector can be dropped in behind the same interface.
- **Analytical SIF model** — PFD, spurious-trip rate, availability, risk `J`, and the
  accuracy-availability gap (`src/algorithms/sif_model.py`).
- **Discrete-event closed-loop simulator** with drift and condition-based retraining
  (`src/algorithms/simulator.py`).
- **Label-free DHI** (PSI, Jensen-Shannon divergence, conformal nonconformity) with a
  Wiener first-passage RUL estimate (`src/algorithms/dhi.py`).
- **Baselines**: reactive HPA, F1-optimal, cost-sensitive, availability-aware (static),
  availability-aware + DHI (full) (`src/algorithms/baselines.py`).
- **Five experiments**: main comparison, accuracy-availability gap, ablation,
  sensitivity (drift, lead time), and stress (noise, missingness, cross-condition).

## Repository layout
```
configs/        base.yaml (all parameters)
src/            data, algorithms, evaluation, visualization, pipeline
experiments/    run_all.py + per-experiment entry points
tests/          pytest unit/integration tests
results/        tables/ (CSV), figures/ (PNG+PDF), logs/, summary.json
docs/           methodology, experimental design, dataset licensing, reproducibility
reports/        experimental_evidence_report.md (generated from results)
scripts/        get_data.sh, make_report.py
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash scripts/get_data.sh            # clones SMD (MIT) into data/raw/ServerMachineDataset
```

## Run
```bash
# everything (tables + figures + summary.json), ~1 minute on a laptop
python experiments/run_all.py --smd-root data/raw/ServerMachineDataset

# a single experiment
python experiments/run_main.py        --smd-root data/raw/ServerMachineDataset
python experiments/run_gap.py         --smd-root data/raw/ServerMachineDataset
python experiments/run_ablation.py    --smd-root data/raw/ServerMachineDataset
python experiments/run_sensitivity.py --smd-root data/raw/ServerMachineDataset
python experiments/run_stress.py      --smd-root data/raw/ServerMachineDataset

# regenerate the evidence report from the result CSVs
python scripts/make_report.py

# fast smoke run (2 machines, 1 seed)
python experiments/run_all.py --smd-root data/raw/ServerMachineDataset --quick
```

## Tests
```bash
pytest -q
```

## Results (headline)
Across all 28 SMD machines (mean over 5 seeds; paired Wilcoxon across machines,
Holm-corrected). See `results/tables/` and `reports/experimental_evidence_report.md`.

| Method | Availability A | Annual downtime (h) | Spurious trips/h | p vs full |
| --- | --- | --- | --- | --- |
| Reactive HPA | 0.887 | 990 | 42.7 | 3.0e-08 |
| F1-optimal detector | 0.906 | 827 | 35.2 | 3.0e-08 |
| Cost-sensitive threshold | 0.912 | 771 | 28.4 | 3.0e-08 |
| Availability-aware (static) | 0.912 | 774 | 23.1 | 3.0e-08 |
| **Availability-aware + DHI (full)** | **0.942** | **506** | **5.3** | — |

Full vs F1-optimal: **+3.7 availability points, -38.8% annual downtime, -85% spurious
trips.** The accuracy-availability gap is positive (mean 0.019 over machines): the
availability-optimal threshold differs sharply from the F1-optimal one (see `fig_gap`).

## Reproducibility
Fixed seeds throughout; `results/summary.json` records the exact configuration,
timings, and library versions. See `docs/reproducibility.md`.

## Mapping to the manuscript
| Artifact | Manuscript element |
| --- | --- |
| `results/tables/main_comparison.csv`, `fig_main_availability` | Table III, Section V-A |
| `results/tables/gap_summary.csv`, `fig_gap` | Fig. 2 / Proposition 1, Section V-B |
| `results/tables/ablation.csv`, `fig_ablation` | Table IV, Section V-C |
| `results/tables/sensitivity_*.csv`, `stress.csv`, `fig_sensitivity_*` | Table V, Section V-D |

## Data and license
- Code: MIT (`LICENSE`).
- SMD is obtained from the OmniAnomaly repository (MIT). See `docs/dataset_licensing.md`.
- No proprietary, customer, or production data is used. Lead time, actuation delay, and
  disruption parameters are configured (not measured) and documented as such.

## Putting it on GitHub (not done automatically)
```bash
git init && git add . && git commit -m "SIF closed-loop reliability: implementation + experiments"
# then create an empty GitHub repo and:
# git remote add origin <url> && git branch -M main && git push -u origin main
```

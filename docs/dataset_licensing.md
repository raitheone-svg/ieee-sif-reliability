# Dataset Licensing and Attribution

## Server Machine Dataset (SMD) — real data used
- Source: https://github.com/NetManAIOps/OmniAnomaly (folder `ServerMachineDataset/`).
- Reference: H. Su, Y. Zhao, C. Niu, R. Liu, W. Sun, D. Pei, "Robust Anomaly Detection
  for Multivariate Time Series through Stochastic Recurrent Neural Network," KDD 2019.
- Scale: 28 machines, 38 metrics each, ~5 weeks at 1-minute cadence, predefined
  train/test split, point-level anomaly labels on the test half.
- License: distributed within the OmniAnomaly repository under the MIT License. The
  dataset's own `LICENSE` file is included when fetched (`data/raw/ServerMachineDataset/LICENSE`).
  Use here is research use consistent with those terms. Redistribution is not performed by
  this repository; `scripts/get_data.sh` fetches it from the upstream source.

## Parametric (not measured) components — clearly distinguished
No public closed-loop production autoscaling dataset exists. The following are
configured modeling parameters (see `configs/base.yaml`), documented as parametric and
**not** presented as measured production data:
- demand arrival rate `lam_d`, lead time `T_lead`, actuation delay `T_act`,
  outage duration `D_out`, oscillation probability `q_osc`, disruption duration `D_sp`,
  and the cost constants `C_out`, `C_sp`.
The detector's miss rate, false-positive rate, and detection-latency distribution are
measured from the real SMD data and scores.

## Data not used
No confidential banking, customer, production, or personally identifiable data is used.

## Optional secondary datasets (not required)
- Microsoft Azure Public Dataset (VM traces), CC-BY-4.0 — could parameterize workload
  dynamics in future work; not required to reproduce the results here.

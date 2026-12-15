# Data

## Server Machine Dataset (SMD)
- Source: https://github.com/NetManAIOps/OmniAnomaly (folder `ServerMachineDataset/`)
- Introduced by Su et al., "Robust Anomaly Detection for Multivariate Time Series
  through Stochastic Recurrent Neural Network," KDD 2019.
- Content: 28 server machines, 38 metrics each, ~5 weeks at 1-minute cadence,
  predefined train/test split, point-level anomaly labels on the test half.
- License: distributed in the OmniAnomaly repository (MIT). See `data/raw/ServerMachineDataset/LICENSE`
  after running the fetch script. Used here for research under those terms.

### Fetch
```
bash scripts/get_data.sh
```
This clones the dataset into `data/raw/ServerMachineDataset/`. The folder is gitignored.

## Note on workload traces
No public *closed-loop production autoscaling* dataset exists. Demand timing and
detection latency are derived from the real SMD anomaly labels and scores; lead time,
actuation delay, and disruption parameters are configured (see `configs/base.yaml`)
and clearly documented as parametric, not measured.

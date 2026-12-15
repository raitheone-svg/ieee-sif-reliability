# Reproducibility

## Environment
- Python 3.10+. Dependencies pinned in `requirements.txt`
  (numpy, pandas, scipy, scikit-learn, matplotlib, pyyaml, tqdm, pytest).
- `results/summary.json` records the Python/NumPy/pandas versions, the full configuration,
  per-experiment timings, and the machine count for the recorded run.

## Determinism
- All randomness flows through seeded NumPy generators (`src/utils/seedutil.py`).
- Each (machine, seed, method) run uses a derived deterministic seed, so results are
  bit-reproducible on a given platform. `pytest` includes a determinism test.

## One-command reproduction
```bash
bash scripts/get_data.sh
python experiments/run_all.py --smd-root data/raw/ServerMachineDataset
python scripts/make_report.py
```
This regenerates every CSV in `results/tables/`, every figure in `results/figures/`,
`results/summary.json`, and `reports/experimental_evidence_report.md`.

## Configuration knobs (`configs/base.yaml`)
- `n_seeds`, `detector.threshold_grid`, `dhi.n_windows` trade runtime for resolution.
- `data.max_train_len` / `data.max_test_len` stride-subsample long series for tractable
  runs; set them to `null` to use full-length series (slower).
- `simulator.*` and `cost.*` are the SIF/operating parameters; `reliability.pfd_target`
  is the SIL-style constraint.

## Note on scale
The default run stride-subsamples each series to <= 6000 points and uses a PCA detector
for speed. Increasing `max_*_len`, `n_seeds`, and swapping in a deep detector does not
change the pipeline or the qualitative findings; it only increases runtime.

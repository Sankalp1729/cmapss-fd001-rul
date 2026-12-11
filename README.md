# Predictive Maintenance and Remaining Useful Life

## Problem

Estimate the number of remaining cycles for NASA's simulated turbofan engines. Compare an age-conditioned median baseline, XGBoost on rolling sensor summaries and a PyTorch GRU that reads the full 30-cycle sequence.

## Decision

Use the estimated remaining useful life to inform maintenance timing. PHM08 measures the asymmetric cost of an error, with divisors of 10 cycles for overestimation and 13 for underestimation. An explicit replacement-cost range remains to be measured.

## Results

The [NASA C-MAPSS FD001 dataset](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) comprises 100 run-to-failure training engines and 100 separately simulated official test engines. The training file contributes 80 development and 20 validation engines. Sensor selection and scaling use development engines. Training targets are capped at 125 cycles. Each official test engine contributes the final observed window, scored against its original target.

| Model | Simulated FD001 test RMSE | Test MAE | NASA PHM08 score |
| --- | ---: | ---: | ---: |
| Age-conditioned median | 35.78 cycles | 28.67 cycles | 7,713.22 |
| XGBoost | 16.25 cycles | 12.20 cycles | 395.31 |
| PyTorch GRU | 15.01 cycles | 10.88 cycles | 374.31 |

The summed PHM08 score applies an exponential penalty with a steeper slope when remaining life is overestimated, because that error implies maintenance would happen later. Lower values are better. FD002–FD004 were outside this evaluation. [NASA score convention](https://ntrs.nasa.gov/api/citations/20205001125/downloads/Run_to_Failure_Simulation_Under_Real_Flight_Conditions_Dataset.pdf#page=6)

The input checks require 26 finite fields, 100 engines per split and consecutive cycles. The Stage A CI definition exercises one offline training epoch on synthetic engines. The measured evaluation used 35 epochs locally. [Public mirror of the FD001 files](https://github.com/zhmou/Turbofan-engine-RUL-prediction/tree/master/datasets/CMAPSSData).

## What did not work

The single-seed FD001 result showed a 1.24-cycle GRU RMSE advantage. Variation between seeds is still unknown.

## Limitations

FD001 contains one operating condition and fault mode. The comparison uses one seed and 100 simulated test engines. The study reports point estimates.

## Reproduce in three commands

```powershell
python -m pip install --require-hashes -r requirements-lock.txt
python fetch_data.py
python train.py
```

## Evidence index

- [Phase 3 RMSE, MAE and NASA scores](artifacts/phase3-rul-2026-12-10.json) and [historical metrics](artifacts/metrics.json)
- Models, predictions, per-engine NASA penalties and commands are saved under each new `artifacts/phase3-rul-run-*` directory.
- [GitHub Actions workflow](.github/workflows/quality.yml)
- [Official holdout comparison and GRU prediction chart](artifacts/results.png)

## Standalone checkout

The data fetcher restores and verifies the benchmark inputs before training. The aggregate JSON and chart are saved evaluations. The interview bundle includes ignored fitted artifacts for demos. A fresh checkout uses the training command above to create its own artifacts.

## Data licences

See source. NASA lists FD001 access as “public” and gives no dataset-specific licence field in its catalog entry. MIT applies to project code. [FD001 catalog](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) · [NASA science-data licences](https://science.data.nasa.gov/about/license)

## Model artifact integrity

Joblib deserializes pickle. Use artifacts and manifests from a trusted local training run. For a known older artifact, `python -m model_artifact path/to/model.joblib` creates its adjacent SHA-256 manifest. The digest verifies the bytes read from disk before the API deserializes them.

## AI assistance

Codex assisted with code, documentation and local tests. Saved reports record the commands and measured results. Codex also assisted with the synthetic smoke checks and Stage A packaging.

The Linux CI lock uses the official CPU build of Torch 2.2.2. Windows uses the pinned PyPI build. The saved benchmark reports contain the observed dependency versions.

[Stage A smoke protocol](docs/STAGE-A-SMOKE.md) · [Learning notes](docs/LEARN/stage-a.md).

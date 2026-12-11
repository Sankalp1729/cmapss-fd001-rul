# Predictive Maintenance and Remaining Useful Life

Estimate the number of remaining cycles for NASA's simulated turbofan engines. Compare an age-conditioned median baseline, XGBoost on rolling sensor summaries and a PyTorch GRU that reads the full 30-cycle sequence.

## Evaluation

The [NASA C-MAPSS FD001 dataset](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) comprises 100 run-to-failure training engines and 100 separately simulated official test engines. The training file contributes 80 development and 20 validation engines. Sensor selection and scaling use development engines. Training targets are capped at 125 cycles. Each official test engine contributes the final observed window, scored against its original target.

| Model | Simulated FD001 test RMSE | Test MAE | NASA PHM08 score |
| --- | ---: | ---: | ---: |
| Age-conditioned median | 35.78 cycles | 28.67 cycles | 7,713.22 |
| XGBoost | 16.25 cycles | 12.20 cycles | 395.31 |
| PyTorch GRU | 15.01 cycles | 10.88 cycles | 374.31 |

The summed PHM08 score applies an exponential penalty with a steeper slope when remaining life is overestimated, because that error implies maintenance would happen later. Lower values are better. FD002–FD004 were outside this evaluation. [NASA score convention](https://ntrs.nasa.gov/api/citations/20205001125/downloads/Run_to_Failure_Simulation_Under_Real_Flight_Conditions_Dataset.pdf#page=6)

The input checks require 26 finite fields, 100 engines per split and consecutive cycles. The GitHub Actions workflow reuses the data check and runs a three-epoch training smoke check. The measured evaluation used 35 epochs locally. [Public mirror of the FD001 files](https://github.com/zhmou/Turbofan-engine-RUL-prediction/tree/master/datasets/CMAPSSData).

## Run

```powershell
python -m pip install -r requirements.txt
python fetch_data.py
python train.py --check-data
python train.py
```

## Evidence

- [Phase 3 RMSE, MAE and NASA scores](artifacts/phase3-rul-2026-12-10.json) and [historical metrics](artifacts/metrics.json)
- Models, predictions, per-engine NASA penalties and commands are saved under each new `artifacts/phase3-rul-run-*` directory.
- [GitHub Actions workflow](.github/workflows/quality.yml)
- [Official holdout comparison and GRU prediction chart](artifacts/results.png)

## Standalone checkout

The data fetcher restores and verifies the benchmark inputs before training. The aggregate JSON and chart are saved evaluations. The interview bundle includes ignored fitted artifacts for demos. A fresh checkout uses the training command above to create its own artifacts.

## AI assistance

Codex assisted with code, documentation and local tests. Saved reports record the commands and measured results. GitHub workflow files are configuration.

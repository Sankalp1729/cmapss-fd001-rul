# Predictive Maintenance and Remaining Useful Life

## Problem

Estimate the remaining useful life (RUL) of NASA's simulated turbofan engines from the last 30 observed cycles. The study compares an age-conditioned median baseline, XGBoost on rolling sensor summaries and a PyTorch GRU on the complete observation window.

## Decision

At the observed snapshot, flag an engine for replacement when its estimated probability of failure within 20 cycles meets the cost-derived threshold. The simulation charges one unit for unnecessary replacement and 2, 5, 10, 20 or 50 units for missing an imminent failure. The primary ratio is 10:1. Correct decisions carry zero incremental error cost. Signed calibration residuals estimate the risk, and a ratio of r uses a cutoff of 1/(1 + r). This applies the same lead time, information and cost assumptions to each model.

At 10:1, the minimum simulated costs were FD001 XGBoost and GRU (14), FD002 XGBoost (15), FD003 GRU (8), and FD004 GRU (18).

## Results

FD001 is retrospective because Phase 3 already evaluated it. The three other official holdouts were evaluated after all fits, model choices and calibration settings were frozen. Each reported metric uses the final observed window per simulated engine and its uncapped RUL. FD002 and FD004 have six operating conditions. K-means on the three standardized operating settings and within-condition sensor normalization were both fit on development engines. The disjoint validation block chose checkpoints, and one synthetic snapshot per calibration engine supplied calibration residuals.

| Simulated holdout | Model | RMSE, cycles | MAE, cycles | Summed PHM08 |
| --- | --- | ---: | ---: | ---: |
| FD001 (retrospective) | Age baseline | 35.76 | 29.72 | 6,863.56 |
| FD001 (retrospective) | XGBoost | 15.77 ± 0.19 | 11.90 ± 0.23 | 390.08 ± 11.36 |
| FD001 (retrospective) | GRU | 15.30 ± 0.47 | 11.38 ± 0.35 | 354.65 ± 33.27 |
| FD002 | Age baseline | 38.06 | 30.81 | 69,134.99 |
| FD002 | XGBoost | 27.51 ± 0.09 | 18.74 ± 0.06 | 11,092.88 ± 397.74 |
| FD002 | GRU | 26.72 ± 0.43 | 17.81 ± 0.26 | 8,139.65 ± 1,021.37 |
| FD003 | Age baseline | 39.72 | 33.19 | 24,201.81 |
| FD003 | XGBoost | 17.34 ± 0.20 | 12.74 ± 0.20 | 749.10 ± 49.21 |
| FD003 | GRU | 13.78 ± 0.56 | 10.49 ± 0.45 | 308.03 ± 41.58 |
| FD004 | Age baseline | 50.37 | 41.55 | 514,418.71 |
| FD004 | XGBoost | 28.90 ± 0.05 | 21.19 ± 0.06 | 6,922.68 ± 112.64 |
| FD004 | GRU | 26.30 ± 0.27 | 18.44 ± 0.28 | 5,274.17 ± 442.58 |

The fitted models report mean ± sample SD across ten seeds on each fixed split. The age baseline is fit once. PHM08 uses divisors of 10 cycles for overestimates and 13 for underestimates in its exponential penalty. [NASA score convention](https://ntrs.nasa.gov/api/citations/20205001125/downloads/Run_to_Failure_Simulation_Under_Real_Flight_Conditions_Dataset.pdf#page=6)

| Simulated holdout | GRU − XGBoost RMSE, cycles (95% CI) | GRU − XGBoost PHM08 (95% CI) |
| --- | ---: | ---: |
| FD001 (retrospective) | -0.48 [-2.41, +1.47] (includes zero) | -35.43 [-161.12, +96.24] (includes zero) |
| FD002 | -0.79 [-1.99, +0.36] (includes zero) | -2,953.23 [-8,661.56, +738.72] (includes zero) |
| FD003 | -3.55 [-6.00, -0.99] | -441.07 [-1,022.26, -55.08] |
| FD004 | -2.60 [-3.96, -1.34] | -1,648.52 [-3,693.70, +548.48] (includes zero) |

The paired bootstrap uses 2,000 draws. Each draw resamples the same engines for both model families and all ten seeds, recomputes each seed’s metric, then averages the seedwise differences. Negative differences favor the GRU under that metric. The intervals are conditional on these fits, splits and observed cohort composition.

| Simulated holdout | Official engines | Nominal 90% coverage, age baseline | XGBoost ensemble | GRU ensemble |
| --- | ---: | ---: | ---: | ---: |
| FD001 (retrospective) | 100 | 90.0% | 88.0% | 93.0% |
| FD002 | 259 | 83.4% | 86.5% | 80.3% |
| FD003 | 100 | 95.0% | 85.0% | 94.0% |
| FD004 | 248 | 79.0% | 67.7% | 75.8% |

Split-conformal ranges calibrate the seed-averaged prediction on held-out training engines. The report includes the coverage counts, conformal radii and mean interval widths.

| Simulated holdout | Imminent engines (≤20 cycles) | Cost at 10:1, age baseline | XGBoost ensemble | GRU ensemble | Lowest point-RMSE ensemble |
| --- | ---: | ---: | ---: | ---: | --- |
| FD001 (retrospective) | 16 | 62 | 14 | 14 | GRU |
| FD002 | 53 | 128 | 15 | 33 | GRU |
| FD003 | 14 | 43 | 10 | 8 | GRU |
| FD004 | 40 | 226 | 24 | 18 | GRU |

| Simulated holdout | Lowest cost at 2:1 | 5:1 | 10:1 | 20:1 | 50:1 |
| --- | --- | --- | --- | --- | --- |
| FD001 (retrospective) | XGBoost | XGBoost | XGBoost / GRU | XGBoost | XGBoost |
| FD002 | XGBoost | XGBoost | XGBoost | XGBoost | XGBoost |
| FD003 | XGBoost | XGBoost | GRU | GRU | GRU |
| FD004 | GRU | GRU | GRU | XGBoost | GRU |

## What did not work

The paired RMSE interval included zero on FD001 and FD002, leaving the direction uncertain.

The paired PHM08 interval included zero on FD001, FD002, and FD004, leaving the direction uncertain.

The GRU fell short of 90% empirical interval coverage on FD002 (80.3%) and FD004 (75.8%).

At 10:1, the lowest ensemble RMSE and minimum replacement cost identified different models on FD002.

## Limitations

- FD001 reused a previously evaluated holdout. Stage B1 uses a dedicated calibration split, so its fitted models and training data differ from the Phase 3 single-seed run.
- Calibration snapshots were truncated using a prespecified sampling rule. NASA’s official test censoring may differ. Empirical test coverage measures that mismatch alongside sampling variation.
- The replacement table uses simulated one-time decisions and assumed costs. It omits repeated inspections, spare inventory, downtime scheduling and field validation. The reported lowest test costs are descriptive.
- The imminent-risk estimate pools calibration residuals across engines. The study omits a separate probability reliability check.
- Each dataset is reported separately. Bootstrap intervals reflect engine sampling under the fixed fitted models and omit uncertainty from selecting new training engines or transferring to a new fleet.

## Reproduce in three steps

Use Python 3.11.9. Choose `requirements-linux-lock.txt` on Linux.

1. Install benchmark dependencies with `python -m pip install --require-hashes -r requirements-lock.txt`.
2. Retrieve and verify NASA's pinned ZIP with `python stage_b1_data.py`.
3. From a clean checkout, run the four cohorts into new directories. The run persists a development freeze receipt before reading each official test split.

   ```text
   python stage_b1.py --dataset FD001 --output runtime/reproduction/FD001
   python stage_b1.py --dataset FD002 --output runtime/reproduction/FD002
   python stage_b1.py --dataset FD003 --output runtime/reproduction/FD003
   python stage_b1.py --dataset FD004 --output runtime/reproduction/FD004
   ```

Chart generation uses the saved predictions. Install the optional [plotting dependencies](requirements-stage-b1-plots.txt) and run `python stage_b1_report.py --run runtime/reproduction --output runtime/reproduction-plots`.

## Evidence index

- [Stage B1 report and provenance](reports/stage-b1-2026-12-11/summary.json) · [Individual seed scores](reports/stage-b1-2026-12-11/per-seed-metrics.csv) · [Simulated replacement sweep](reports/stage-b1-2026-12-11/simulated-cost-sweep.csv)
- [Per-engine signed error against true RUL](reports/stage-b1-2026-12-11/engine-errors.png) · [Per-engine PHM08 penalties](reports/stage-b1-2026-12-11/phm08-penalties.png)
- [Frozen protocol v2](protocols/stage-b1-v2.json) · [FD004 count amendment](protocols/stage-b1-fd004-count-amendment.json) · [Pinned NASA release](data-sources-stage-b1.json)
- [Phase 3 single-seed benchmark](artifacts/phase3-rul-2026-12-10.json) · [Historical chart](artifacts/results.png)
- [Stage B1 learning notes](docs/LEARN/stage-b1.md) · [GitHub Actions definition](.github/workflows/quality.yml)

The dated local run directories contain raw benchmark predictions, bootstrap draws, calibration rows, model weights and SHA-256 receipts. The FD004 archive members contain 249 training engines and 248 test engines. The catalog and bundled readme transpose those counts. The correction was recorded from the training input and published dataset metadata before fitting FD004 or evaluating its holdout. [Published dataset counts](https://pure.tudelft.nl/ws/portalfiles/portal/149078568/1_s2.0_S095183202300114X_main.pdf#page=3)

## Data licences

See source. NASA marks the archive public and lists its license as unspecified. MIT covers the code. [NASA archive resource](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data/resource/5224bcd1-ad61-490b-93b9-2817288accb8) · [NASA science-data licences](https://science.data.nasa.gov/about/license)

## Model artifact integrity

Stage B1 writes native XGBoost model JSON and PyTorch weights, with their SHA-256 values in the development freeze receipt. The legacy Phase 3 joblib files require a trusted source and the adjacent integrity manifest because joblib deserializes pickle.

## AI assistance

Codex assisted with code, documentation and tests and executed the recorded Stage B1 benchmark runs. The evidence records the exact fit commits, seeds and package versions.

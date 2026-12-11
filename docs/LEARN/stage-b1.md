# Stage B1 | Engine life and replacement decisions

## What changed

The experiment compares an age baseline, XGBoost and a GRU on each NASA C-MAPSS cohort of simulated engines. The engine split stays fixed while ten seeds change the fitted models. Development engines determine sensor transformations. Validation engines select GRU checkpoints. A separate set of calibration engines provides errors for uncertainty intervals and the replacement rule. The official test engines measure all three after those decisions are frozen. FD001 is retrospective because it was used in Phase 3.

The test comparison resamples whole engines. Every model and seed receives the same sampled engine IDs on a bootstrap draw. The maintenance simulation asks whether a replacement should happen at one snapshot. An unnecessary replacement costs one assumed unit and a missed engine within 20 cycles of failure costs more. A single cost ratio cannot describe every fleet.

## Interview questions

1. **Why do you report both a seed SD and a paired interval?** The seed SD changes model randomness on the same data and split. The paired interval changes which test engines appear in a draw, reuses the fitted models, and evaluates both arms on the same draw. It keeps engine difficulty paired and leaves out model refit and fleet-shift uncertainty.
2. **Why could a 90% conformal interval cover fewer than 90% of official engines?** The conformal argument assumes calibration and evaluation examples are exchangeable. Calibration uses artificial truncation of completed training runs, while the official test data follow NASA’s own truncation. A different distribution of remaining life or operating regimes can change the empirical coverage.
3. **Why can the lowest RMSE model lose on replacement cost?** RMSE considers errors everywhere. This rule considers errors around a 20-cycle horizon and charges different prices for missed failures and unnecessary replacements. If imminent failure has probability p, waiting costs p times the late cost and replacing costs (1 − p) times the early cost. Their equality gives the cutoff.

## Break-it exercises

1. On the synthetic normalization test, fit the scaler on the shifted holdout and predict whether the transformed means will remain positive.
2. Modify the paired bootstrap unit test to resample XGBoost engine IDs independently. Predict what happens to its comparison when both arms have identical predictions.
3. Using the saved cost sweep only, compare early replacements and missed imminent failures as the late cost moves from 2 to 50. Identify any changes in the lowest-cost model.

## Five-line whiteboard sketch

```text
Official training engines → development | checkpoint validation | calibration
Development → condition centroids + sensor scaling → GRU and XGBoost, ten seeds each
Calibration snapshots → absolute residual radius + signed residual risk
Frozen fit + official test snapshot → predictions + paired engine bootstrap
20-cycle risk + assumed cost ratio → replace now | wait → simulated costs
```

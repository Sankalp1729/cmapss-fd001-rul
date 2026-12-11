# Stage A smoke protocol

This fixture covers 960 generated sensor cycles. Seed 42. Use twelve simulated trajectories and keep engine IDs disjoint across fit and validation. Exercise the existing windows and GRU at one epoch plus a small XGBoost regression. Require finite predictions.

The run checks the production-shaped entry points on fixture inputs. Historical benchmark JSON stays archived and available for comparison. This smoke command uses no external training dataset.

```sh
python smoke_train.py --output runtime/stage-a-smoke
```

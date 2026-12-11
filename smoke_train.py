"""Exercise the RUL feature pipeline and both model families on synthetic engines."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from model_artifact import write_manifest
from train import SEED, tabular, tensors, train_sequence, windows


def smoke(output):
    rng = np.random.default_rng(SEED)
    cycles = np.tile(np.arange(1, 81), 12)
    labels = pd.DataFrame({"engine": np.repeat(np.arange(1, 13), 80), "cycle": cycles})
    sensors = ["sensor_1", "sensor_2"]
    labels[sensors[0]] = cycles / 80 + rng.normal(0, .1, len(cycles))
    labels[sensors[1]] = 1 - cycles / 80 + rng.normal(0, .2, len(cycles))
    train, validation = labels[labels.engine < 10], labels[labels.engine >= 10]
    scaler = StandardScaler().fit(train[sensors])
    a, a_meta, a_y = windows(train, sensors, scaler)
    b, b_meta, b_y = windows(validation, sensors, scaler)
    tree = XGBRegressor(n_estimators=20, n_jobs=1, random_state=SEED).fit(tabular(a, a_meta), a_y)
    recurrent, _ = train_sequence(tensors(a, a_meta, a_y), tensors(b, b_meta, b_y), epochs=1)
    assert np.isfinite(tree.predict(tabular(b, b_meta))).all()
    with torch.no_grad():
        assert torch.isfinite(recurrent(*tensors(b, b_meta, b_y)[:2])).all()
    output.mkdir(parents=True)
    tree_path, gru_path = output / "xgboost.joblib", output / "gru_weights.pt"
    joblib.dump(tree, tree_path)
    torch.save(recurrent.state_dict(), gru_path)
    print(json.dumps({"data_basis": "synthetic engine smoke fixture", "seed": SEED, "rows": len(labels),
                      "model_checks": "pass", "model_sha256": {p.name: write_manifest(p) for p in (tree_path, gru_path)}}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    smoke(parser.parse_args().output)

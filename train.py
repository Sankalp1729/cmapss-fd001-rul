import argparse
import copy
import hashlib
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor

from model_artifact import write_manifest

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
WINDOW = 30
CAP = 125
SEED = 42
SENSORS = [f"sensor_{n}" for n in range(1, 22)]
COLUMNS = ["engine", "cycle", "setting_1", "setting_2", "setting_3", *SENSORS]


def load_trajectories(split):
    path = ROOT / "data" / f"{split}_FD001.txt"
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.shape[1] != len(COLUMNS) or frame.empty or not np.isfinite(frame).all().all():
        raise ValueError(f"Invalid sensor matrix in {path.name}")
    frame.columns = COLUMNS
    frame = frame.sort_values(["engine", "cycle"], ignore_index=True)
    expected_cycle = frame.groupby("engine").cumcount() + 1
    if frame.engine.nunique() != 100 or not frame.cycle.eq(expected_cycle).all():
        raise ValueError(f"Expected 100 engines with consecutive cycles in {path.name}")
    return frame


def load_labels():
    values = np.loadtxt(ROOT / "data" / "RUL_FD001.txt", ndmin=1)
    if values.shape != (100,) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected 100 finite remaining-lifetime test labels.")
    return dict(zip(range(1, 101), values))


def windows(frame, sensors, scaler, final_rul=None):
    matrices = []
    meta = []
    targets = []
    for engine, trace in frame.groupby("engine", sort=True):
        observations = trace[sensors]
        observed = (scaler.transform(observations) if scaler is not None else observations.to_numpy()).astype("float32")
        padded = np.concatenate([np.repeat(observed[:1], WINDOW - 1, axis=0), observed])
        trajectory = np.lib.stride_tricks.sliding_window_view(padded, WINDOW, axis=0).transpose(0, 2, 1)
        cycle = trace.cycle.to_numpy()
        if final_rul is None:
            matrices.extend(trajectory[::2])
            meta.extend((int(engine), int(c)) for c in cycle[::2])
            targets.extend(np.minimum(CAP, cycle[-1] - cycle[::2]))
        else:
            matrices.append(trajectory[-1])
            meta.append((int(engine), int(cycle[-1])))
            targets.append(final_rul[engine])
    return np.stack(matrices), pd.DataFrame(meta, columns=["engine", "cycle"]), np.asarray(targets)


def tabular(sequences, meta):
    return np.column_stack([meta.cycle, sequences[:, -1], sequences.mean(axis=1),
                            sequences.std(axis=1), sequences[:, -1] - sequences[:, 0]])


class GRU(nn.Module):
    def __init__(self, sensors):
        super().__init__()
        self.gru = nn.GRU(sensors, 32, batch_first=True)
        self.head = nn.Sequential(nn.Linear(33, 24), nn.ReLU(), nn.Linear(24, 1))

    def forward(self, sequences, age):
        _, state = self.gru(sequences)
        return self.head(torch.cat([state[-1], age[:, None]], dim=1)).squeeze(1)


def tensors(sequences, metadata, target):
    return (torch.from_numpy(sequences), torch.tensor(metadata.cycle.to_numpy() / 200, dtype=torch.float32),
            torch.tensor(target / CAP, dtype=torch.float32))


def train_sequence(training, validation, epochs, *, seed=SEED, threads=2):
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    model = GRU(training[0].shape[2])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    loss = nn.MSELoss()
    batches = DataLoader(TensorDataset(*training), batch_size=256, shuffle=True,
                         generator=torch.Generator().manual_seed(seed))
    best, state = float("inf"), None
    for _ in range(epochs):
        model.train()
        for sequences, age, target in batches:
            optimizer.zero_grad()
            loss(model(sequences, age), target).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss(model(*validation[:2]), validation[2]).item()
        if val_loss < best:
            best, state = val_loss, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model, float(np.sqrt(best) * CAP)


def summary(target, prediction):
    return {"rmse_cycles": float(np.sqrt(mean_squared_error(target, prediction))),
            "mae_cycles": float(mean_absolute_error(target, prediction)),
            "nasa_phm08_score": float(nasa_penalties(target, prediction).sum())}


def nasa_penalties(target, prediction):
    """Score each engine under the FD001 PHM08 convention. Lower is better."""
    target, prediction = np.asarray(target, dtype=float), np.asarray(prediction, dtype=float)
    if target.shape != prediction.shape or not (np.isfinite(target).all() and np.isfinite(prediction).all()):
        raise ValueError("NASA scoring requires aligned finite predictions and targets.")
    error = prediction - target
    return np.expm1(np.where(error < 0, -error / 13, error / 10))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, record):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Train and score two FD001 RUL models.")
    parser.add_argument("--epochs", default=35, type=int)
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--report", type=Path, help="Also save the aggregate report at this new path.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    sources = json.loads((ROOT / "data-sources.json").read_bytes())
    for name, source in sources.items():
        if sha256(ROOT / "data" / name) != source["sha256"]:
            raise ValueError(f"Input differs from the pinned FD001 snapshot: {name}")
    train, test, labels = load_trajectories("train"), load_trajectories("test"), load_labels()
    assert sorted(test.engine.unique()) == list(labels)
    print(f"Data checks passed: {len(train):,} training cycles, {len(test):,} test cycles.")
    if args.check_data:
        return
    if args.report and args.report.exists():
        raise FileExistsError(args.report)
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("Commit the FD001 evaluation code before producing evidence.")
    now = datetime.now(timezone.utc)
    run = OUT / now.strftime("phase3-rul-run-%Y%m%dT%H%M%S.%fZ")
    run.mkdir(parents=True)
    provenance = {"command": ["python.exe", *sys.orig_argv[1:]],
                  "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  "started_at_utc": now.isoformat(), "input_files": sources, "seed": SEED, "python": sys.version,
                  "os": platform.platform(), "packages": {name: metadata.version(name) for name in
                       ("numpy", "pandas", "scikit-learn", "torch", "xgboost", "joblib")},
                  "run_directory": run.relative_to(ROOT).as_posix()}
    save(run / "run-start.json", provenance)
    print(f"Run evidence {provenance['run_directory']}", flush=True)
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    dev_indices, val_indices = next(split.split(train, groups=train.engine))
    development, validation = train.iloc[dev_indices], train.iloc[val_indices]
    sensors = development[SENSORS].std().loc[lambda s: s > 1e-5].index.to_list()
    scaler = StandardScaler().fit(development[sensors])
    a, a_meta, a_y = windows(development, sensors, scaler)
    b, b_meta, b_y = windows(validation, sensors, scaler)
    c, c_meta, c_y = windows(test, sensors, scaler, labels)
    assert set(a_meta.engine).isdisjoint(b_meta.engine)
    xgb = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=.035,
                       min_child_weight=8, subsample=.85, random_state=SEED, n_jobs=3)
    xgb.fit(tabular(a, a_meta), a_y)
    gru, gru_val_rmse = train_sequence(tensors(a, a_meta, a_y), tensors(b, b_meta, b_y), args.epochs)
    with torch.no_grad():
        gru_predictions = (gru(*tensors(c, c_meta, c_y)[:2]).numpy() * CAP).clip(0)
    lifetimes = development.groupby("engine").cycle.max().to_numpy()
    baseline = []
    for age in c_meta.cycle:
        survivors = lifetimes[lifetimes >= age]
        baseline.append(np.median(survivors) - age if len(survivors) else 0.)
    predictions = {"age_conditioned_baseline": baseline, "xgboost": xgb.predict(tabular(c, c_meta)).clip(0),
                   "gru": gru_predictions}
    holdout = {name: summary(c_y, values) for name, values in predictions.items()}
    c_meta.assign(actual_rul=c_y, **predictions).to_csv(run / "test_predictions.csv", index=False, mode="x", lineterminator="\n")
    penalties = {name: nasa_penalties(c_y, values) for name, values in predictions.items()}
    c_meta.assign(**penalties).to_csv(run / "nasa-penalties.csv", index=False, mode="x", lineterminator="\n")
    joblib.dump({"model": xgb, "scaler": scaler, "sensors": sensors, "window": WINDOW}, run / "xgboost.joblib")
    torch.save({"state_dict": gru.state_dict(), "sensors": sensors, "window": WINDOW},
               run / "gru_weights.pt")
    write_manifest(run / "xgboost.joblib")
    write_manifest(run / "gru_weights.pt")
    results = {"provenance": provenance, "dataset": "NASA C-MAPSS FD001 (simulated engines)",
               "data_basis": "One final observed window per official test engine, with uncapped test RUL labels",
               "nasa_score": {"penalty": "expm1(abs(error)/scale) summed over engines", "error": "predicted minus actual RUL",
                              "underpredict_scale": 13, "overpredict_scale": 10},
               "development_engines": int(development.engine.nunique()),
               "validation_engines": int(validation.engine.nunique()), "test_engines": len(labels),
               "window": WINDOW, "training_label_cap": CAP, "sequence_epochs": args.epochs,
               "validation_rmse_cycles": {"gru": gru_val_rmse, "xgboost":
                   summary(b_y, xgb.predict(tabular(b, b_meta)).clip(0))["rmse_cycles"]},
               "official_test_set": holdout,
               "evidence_sha256": {name: sha256(run / name) for name in ("test_predictions.csv", "nasa-penalties.csv")}}
    save(run / "metrics.json", results)
    if args.report:
        save(args.report, results)
    save(run / "run.json", {**provenance, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                            "report_sha256": sha256(run / "metrics.json")})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

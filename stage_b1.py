"""Train and score a preregistered C-MAPSS cohort."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from stage_b1_data import (
    ARCHIVE,
    SOURCE_MANIFEST,
    SensorNormalization,
    calibration_snapshots,
    read_labels,
    read_trajectories,
    split_engines,
    verify_archive,
)
from stage_b1_metrics import (
    AGE,
    RMSE,
    aggregate_metrics,
    conformal_radius,
    evaluate_intervals,
    imminent_risk,
    paired_bootstrap,
    replacement_sweep,
)
from train import CAP, ROOT, WINDOW, nasa_penalties, save, sha256, summary, tabular, tensors, train_sequence, windows

PROTOCOL = "protocols/stage-b1-v2.json"
FD004_AMENDMENT = "protocols/stage-b1-fd004-count-amendment.json"
MODELS = (AGE, "xgboost", "gru")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def provenance(args, protocol, protocol_bytes, source, cohort):
    if git("status", "--porcelain"):
        raise ValueError("Commit the evaluation code and protocol before running the benchmark.")
    frozen_commit = git("log", "-1", "--format=%H", "--", PROTOCOL).decode().strip()
    if not frozen_commit or git("show", f"{frozen_commit}:{PROTOCOL}") != protocol_bytes:
        raise ValueError("The protocol bytes must match the frozen commit.")
    filenames = [f"{split}_{args.dataset}.txt" for split in ("train", "test", "RUL")]
    if (protocol["preprocessing"]["window_cycles"], protocol["preprocessing"]["training_label_cap"]) != (WINDOW, CAP):
        raise ValueError("Protocol window and training cap must match the frozen implementation.")
    lock = ROOT / ("requirements-lock.txt" if sys.platform == "win32" else "requirements-linux-lock.txt")
    dependencies = ("numpy", "pandas", "scipy", "scikit-learn", "torch", "xgboost", "threadpoolctl")
    return {
        "dataset": args.dataset, "status": cohort["status"], "simulated_engines": True,
        "command": [Path(sys.executable).name, *sys.orig_argv[1:]],
        "git_commit": git("rev-parse", "HEAD").decode().strip(), "started_at_utc": utc_now(),
        "protocol": {"path": PROTOCOL, "commit": frozen_commit,
                     "sha256": hashlib.sha256(protocol_bytes).hexdigest()},
        "input": {"archive_url": source["archive_url"], "archive_sha256": source["archive_sha256"],
                  "member_sha256": {name: source["files"][name] for name in filenames}},
        "seeds": {"model": protocol["models"]["seeds"], "split": protocol["split"]["seed"],
                  "calibration": protocol["split"]["calibration_snapshot_seed"],
                  "conditions": protocol["preprocessing"]["condition_seed"], "bootstrap": protocol["bootstrap"]["seed"]},
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
                        "logical_cpus": os.cpu_count(), "lock_path": lock.name, "lock_sha256": sha256(lock),
                        "packages": {name: metadata.version(name) for name in dependencies}},
    }


def feature_set(frame, normalizer, labels=None):
    normalized = normalizer.normalize(frame)
    sequence, meta, actual = windows(normalized, normalizer.sensors, None, labels)
    return meta, actual, tensors(sequence, meta, actual), tabular(sequence, meta)


def age_predictions(ages, lifetimes):
    def estimate(age):
        survivors = lifetimes[lifetimes >= age]
        return float(np.median(survivors) - age) if len(survivors) else 0.0

    return np.array([estimate(age) for age in ages])


def predict(trained, features, lifetimes):
    meta, _, sequence, table = features
    with torch.inference_mode():
        gru = np.stack([(model(*sequence[:2]).numpy() * CAP).clip(0) for _, model in trained])
    xgb = np.stack([model.predict(table).clip(0) for model, _ in trained])
    return {AGE: age_predictions(meta.cycle, lifetimes)[None, :], "xgboost": xgb, "gru": gru}


def write_csv(frame, path):
    frame.to_csv(path, index=False, mode="x", lineterminator="\n")


def fit_models(config, training, validation, run):
    fitted, validation_scores = [], {}
    weights = run / "models"
    weights.mkdir()
    for number, seed in enumerate(config["seeds"], start=1):
        print(f"Training seed {seed} ({number}/{len(config['seeds'])})", flush=True)
        xgb = XGBRegressor(**config["xgboost"], random_state=seed, n_jobs=config["training_threads_per_model"])
        xgb.fit(training[3], training[1])
        gru, val_rmse = train_sequence(training[2], validation[2], config["gru_epochs"],
                                      seed=seed, threads=config["training_threads_per_model"])
        xgb.save_model(weights / f"xgboost-{seed}.json")
        torch.save(gru.state_dict(), weights / f"gru-{seed}.pt")
        validation_scores[seed] = {"gru": val_rmse, "xgboost": summary(validation[1], xgb.predict(validation[3]).clip(0))[RMSE]}
        print(f"Finished seed {seed}", flush=True)
        fitted.append((xgb, gru))
    return fitted, validation_scores


def evaluate(actual, meta, seeded, residuals, radii, protocol, run):
    predictions = {name: values.mean(axis=0, dtype=float) for name, values in seeded.items()}
    comparison, draws = paired_bootstrap(actual, seeded["gru"], seeded["xgboost"], protocol["bootstrap"])
    write_csv(pd.DataFrame(draws).rename_axis("draw").reset_index(), run / "paired-bootstrap-draws.csv")
    per_seed = []
    for name, values in seeded.items():
        seeds = [None] if name == AGE else protocol["models"]["seeds"]
        for seed, prediction in zip(seeds, values, strict=True):
            rows = meta.assign(model=name, seed=seed, actual_rul=actual, predicted_rul=prediction,
                               phm08_penalty=nasa_penalties(actual, prediction))
            per_seed.append(rows)
    write_csv(pd.concat(per_seed, ignore_index=True), run / "seeded-test-predictions.csv")

    intervals, risks, rows = {}, {}, []
    for name, prediction in predictions.items():
        intervals[name], lower, upper = evaluate_intervals(actual, prediction, radii[name])
        risks[name] = imminent_risk(prediction, residuals[name], protocol["replacement"]["lead_cycles"])
        rows.append(meta.assign(model=name, actual_rul=actual, predicted_rul=prediction,
                                error_cycles=prediction - actual, phm08_penalty=nasa_penalties(actual, prediction),
                                rul_lower=lower, rul_upper=upper, imminent_risk=risks[name]))
    write_csv(pd.concat(rows, ignore_index=True), run / "ensemble-test-predictions.csv")
    ensemble_metrics = {name: summary(actual, prediction) for name, prediction in predictions.items()}
    best_rmse = min(ensemble_metrics, key=lambda name: ensemble_metrics[name][RMSE])
    return {"per_seed_summary": {name: aggregate_metrics(actual, values) for name, values in seeded.items()},
            "ensemble_metrics": ensemble_metrics, "paired_gru_minus_xgboost": comparison,
            "conformal_coverage_target": protocol["conformal"]["coverage_target"], "intervals": intervals,
            "simulated_replacement": replacement_sweep(actual, risks, best_rmse, protocol["replacement"])}


def run_evaluation(args, protocol, source, cohort, record):
    run = args.output
    run.mkdir(parents=True, exist_ok=False)
    save(run / "run-start.json", record)
    dataset, hashes = args.dataset, source["files"]
    verify_archive(ARCHIVE, source)
    with threadpool_limits(limits=protocol["models"]["training_threads_per_model"]), ZipFile(ARCHIVE) as archive:
        frame = read_trajectories(archive, f"train_{dataset}.txt", hashes, cohort["development_source_engines"])
        splits = split_engines(frame, protocol["split"])
        split_ids = {name: sorted(int(i) for i in data.engine.unique()) for name, data in splits.items()}
        development = splits["development"]
        normalizer = SensorNormalization(development, cohort["conditions"], protocol["preprocessing"])
        lifetimes = development.groupby("engine").cycle.max().to_numpy()
        training = feature_set(development, normalizer)
        validation = feature_set(splits["validation"], normalizer)
        print(f"{dataset} development windows={len(training[1])}; validation windows={len(validation[1])}", flush=True)
        fitted, validation_scores = fit_models(protocol["models"], training, validation, run)
        prefixes, labels = calibration_snapshots(splits["calibration"], protocol["split"]["calibration_snapshot_seed"])
        calibrate = feature_set(prefixes, normalizer, labels)
        calibration_predictions = {name: values.mean(axis=0, dtype=float)
                                   for name, values in predict(fitted, calibrate, lifetimes).items()}
        residuals = {name: calibrate[1] - prediction for name, prediction in calibration_predictions.items()}
        radii = {name: conformal_radius(residual, protocol["conformal"]["coverage_target"])
                 for name, residual in residuals.items()}
        write_csv(calibrate[0].assign(actual_rul=calibrate[1], **calibration_predictions), run / "calibration.csv")
        save(run / "development-freeze.json", {
            "frozen_at_utc": utc_now(), "engine_ids": split_ids, "normalization": normalizer.audit(),
            "development_lifetimes": lifetimes.tolist(), "validation_rmse": validation_scores, "radii": radii,
            "calibration_sha256": sha256(run / "calibration.csv"),
            "weights_sha256": {path.name: sha256(path) for path in sorted((run / "models").iterdir())},
            "simulated_replacement_protocol": protocol["replacement"],
        })
        save(run / "holdout-opened.json", {"dataset": dataset, "opened_at_utc": utc_now(),
                                         "prior_freeze_sha256": sha256(run / "development-freeze.json")})
        print(f"Opening {dataset} holdout for a single evaluation", flush=True)
        test = read_trajectories(archive, f"test_{dataset}.txt", hashes, cohort["test_engines"])
        labels = read_labels(archive, f"RUL_{dataset}.txt", hashes, cohort["test_engines"])
        test_features = feature_set(test, normalizer, labels)
        meta, actual = test_features[:2]
        seeded = predict(fitted, test_features, lifetimes)
        evaluation = evaluate(actual, meta, seeded, residuals, radii, protocol, run)
        save(run / "metrics.json", {"provenance": record, "cohort": cohort,
                                   "split_counts": {name: len(ids) for name, ids in split_ids.items()}, **evaluation})
    files = sorted(path for path in run.iterdir() if path.is_file() and path.suffix in {".json", ".csv"})
    save(run / "run.json", {**record, "finished_at_utc": utc_now(), "holdout_evaluations": 1,
                           "evidence_sha256": {path.name: sha256(path) for path in files}})
    print(f"Finished {dataset}. Evidence in {run.relative_to(ROOT)}", flush=True)


def main():
    protocol_bytes = (ROOT / PROTOCOL).read_bytes()
    protocol = json.loads(protocol_bytes)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(protocol["datasets"]), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.output.is_relative_to((ROOT / "runtime").resolve()):
        parser.error("Use a new output folder inside runtime/ for append-only run evidence.")
    source = json.loads(SOURCE_MANIFEST.read_bytes())
    cohort = protocol["datasets"][args.dataset]
    record = provenance(args, protocol, protocol_bytes, source, cohort)
    if args.dataset == "FD004":
        amendment_bytes = (ROOT / FD004_AMENDMENT).read_bytes()
        amendment_commit = git("log", "-1", "--format=%H", "--", FD004_AMENDMENT).decode().strip()
        if not amendment_commit or git("show", f"{amendment_commit}:{FD004_AMENDMENT}") != amendment_bytes:
            raise ValueError("FD004 count amendment must match its committed bytes.")
        amendment = json.loads(amendment_bytes)
        cohort = {**cohort, **{field: amendment[field] for field in ("development_source_engines", "test_engines")}}
        record["fd004_count_amendment"] = {"path": FD004_AMENDMENT, "commit": amendment_commit,
                                           "sha256": hashlib.sha256(amendment_bytes).hexdigest()}
    run_evaluation(args, protocol, source, cohort, record)


if __name__ == "__main__":
    main()

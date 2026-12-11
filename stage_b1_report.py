"""Verify Stage B1 run receipts and plot the saved test predictions."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")

from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.ticker import StrMethodFormatter  # noqa: E402

DATASETS = ("FD001", "FD002", "FD003", "FD004")
MODELS = {
    "age_conditioned_baseline": ("Age baseline", "#727d90", "o"),
    "xgboost": ("XGBoost", "#1a658e", "s"),
    "gru": ("GRU", "#c34324", "^"),
}


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, payload):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(payload, out, indent=2, allow_nan=False)
        out.write("\n")


def load_runs(source, protocol_path):
    protocol_hash = digest(protocol_path)
    reports, test_rows = {}, {}
    for dataset in DATASETS:
        run = source / dataset
        receipt = read_json(run / "run.json")
        if receipt["dataset"] != dataset or receipt["holdout_evaluations"] != 1:
            raise ValueError(f"Expected one completed evaluation for {dataset}")
        if receipt["protocol"]["sha256"] != protocol_hash:
            raise ValueError(f"Protocol digest mismatch: {dataset}")
        for filename, expected in receipt["evidence_sha256"].items():
            if digest(run / filename) != expected:
                raise ValueError(f"Evidence changed: {dataset}/{filename}")
        freeze = read_json(run / "development-freeze.json")
        opened = read_json(run / "holdout-opened.json")
        if (opened["prior_freeze_sha256"] != digest(run / "development-freeze.json")
                or not receipt["started_at_utc"] <= freeze["frozen_at_utc"] < opened["opened_at_utc"]
                <= receipt["finished_at_utc"]):
            raise ValueError(f"Holdout sequencing failed: {dataset}")
        reports[dataset] = read_json(run / "metrics.json")
        test_rows[dataset] = pd.read_csv(run / "ensemble-test-predictions.csv")
    return reports, test_rows


def plot_engines(test_rows, output, penalty):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelcolor": "#27374b", "axes.edgecolor": "#ccd5de",
                         "xtick.color": "#38495b", "ytick.color": "#38495b"})
    figure, panels = plt.subplots(2, 2, figsize=(12, 7.4))
    figure.subplots_adjust(left=.105 if penalty else .085, right=.98, bottom=.095, top=.82, wspace=.24, hspace=.38)
    for axis, (dataset, rows) in zip(panels.flat, test_rows.items(), strict=True):
        cohort = "retrospective" if dataset == "FD001" else "fresh holdout"
        axis.set_title(f"{dataset}  |  {rows.engine.nunique()} engines  ·  {cohort}", loc="left",
                       fontsize=11, weight="bold", color="#172e43")
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dce5ed", linewidth=.75)
        axis.spines[["top", "right"]].set_visible(False)
        if penalty:
            axis.set_xlabel("Official test engine ID")
            axis.set_ylabel("PHM08 penalty (symlog)")
            axis.set_yscale("symlog", linthresh=1)
            decades = max(1, math.ceil(math.log10(max(1, rows.phm08_penalty.max()))))
            axis.set_yticks([0] + [10 ** power for power in range(decades + 1)])
            axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            axis.set_ylim(-.025, 10 ** decades * 1.05)
        else:
            axis.set_xlabel("True remaining life (cycles)")
            axis.set_ylabel("Predicted minus true RUL (cycles)")
            axis.axhline(0, color="#475568", linewidth=.9, linestyle="--")
        for model, (label, color, marker) in MODELS.items():
            subset = rows.loc[rows.model == model]
            x = subset.engine if penalty else subset.actual_rul
            y = subset.phm08_penalty if penalty else subset.error_cycles
            axis.scatter(x, y, color=color, label=label, marker=marker, s=17,
                         alpha=.58 if model != "age_conditioned_baseline" else .32, edgecolors="none")
    title = "PHM08 penalty by test engine" if penalty else "Remaining-life error by test engine"
    subtitle = ("NASA C-MAPSS · Simulated turbofans · Higher penalties indicate more costly prediction errors"
                if penalty else "NASA C-MAPSS · Simulated turbofans · Positive errors predict more remaining life")
    figure.text(.085, .961, title, va="top", fontsize=21, color="#172e43", weight="bold")
    figure.text(.085, .910, subtitle, va="top", color="#425870", fontsize=10)
    handles, labels = panels.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper right", bbox_to_anchor=(.98, .905),
                  frameon=False, ncols=3, labelcolor="#27374b", fontsize=9)
    path = output / ("phm08-penalties.png" if penalty else "engine-errors.png")
    with path.open("xb") as image:
        figure.savefig(image, dpi=170, format="png", facecolor="white")
    plt.close(figure)


def write_cost_sweep(reports, path):
    rows = []
    for dataset, report in reports.items():
        for point in report["simulated_replacement"]["sweep"]:
            for name, policy in point["policies"].items():
                rows.append({"simulated_dataset": dataset, "late_to_early_ratio": point["late_to_early_ratio"],
                             "risk_cutoff": point["risk_cutoff"], "model": name, **policy})
    pd.DataFrame(rows).to_csv(path, index=False, mode="x", lineterminator="\n")


def write_seed_scores(run, path):
    parts = []
    for dataset in DATASETS:
        raw = pd.read_csv(run / dataset / "seeded-test-predictions.csv")
        raw["seed"] = raw.seed.astype("Int64")
        error = raw.predicted_rul - raw.actual_rul
        raw = raw.assign(square_error=error ** 2, absolute_error=error.abs())
        scores = raw.groupby(["model", "seed"], dropna=False).agg(
            rmse_cycles=("square_error", lambda values: values.mean() ** .5),
            mae_cycles=("absolute_error", "mean"),
            nasa_phm08_score=("phm08_penalty", "sum"),
        ).reset_index()
        parts.append(scores.assign(simulated_dataset=dataset))
    scores = pd.concat(parts, ignore_index=True)
    fields = ["simulated_dataset", "model", "seed", "rmse_cycles", "mae_cycles", "nasa_phm08_score"]
    scores.to_csv(path, columns=fields, index=False, mode="x", lineterminator="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("protocols/stage-b1-v2.json"))
    args = parser.parse_args()
    reports, test_rows = load_runs(args.run, args.protocol)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "summary.json", reports)
    write_cost_sweep(reports, args.output / "simulated-cost-sweep.csv")
    write_seed_scores(args.run, args.output / "per-seed-metrics.csv")
    plot_engines(test_rows, args.output, penalty=False)
    plot_engines(test_rows, args.output, penalty=True)
    write_json(args.output / "report-run.json", {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": [Path(sys.executable).name, *sys.orig_argv[1:]],
        "fit_git_commits": sorted({report["provenance"]["git_commit"] for report in reports.values()}),
        "report_script_sha256": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "report_script_hash_line_endings": "LF",
        "protocol_sha256": digest(args.protocol),
        "python": sys.version, "platform": platform.platform(),
        "packages": {name: metadata.version(name) for name in ("matplotlib", "numpy", "pandas")},
        "cohort_run_receipt_sha256": {name: digest(args.run / name / "run.json") for name in reports},
        "report_file_sha256": {path.name: digest(path) for path in sorted(args.output.iterdir())},
    })


if __name__ == "__main__":
    main()

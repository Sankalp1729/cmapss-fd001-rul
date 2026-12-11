"""Engine-level uncertainty and the simulated replacement decision."""

import math

import numpy as np

from train import nasa_penalties, summary

RMSE = "rmse_cycles"
PHM08 = "nasa_phm08_score"
AGE = "age_conditioned_baseline"


def aggregate_metrics(actual, seeded):
    scores = [summary(actual, prediction) for prediction in seeded]
    return {metric: {"mean": float(np.mean([row[metric] for row in scores])),
                     "sample_sd": float(np.std([row[metric] for row in scores], ddof=1)) if len(scores) > 1 else None}
            for metric in scores[0]}


def paired_bootstrap(actual, gru, xgb, config):
    actual, gru, xgb = (np.asarray(x, dtype=float) for x in (actual, gru, xgb))
    if gru.shape != xgb.shape or gru.ndim != 2 or actual.shape != gru.shape[1:]:
        raise ValueError("Expect matched seed-by-engine predictions and one target per engine")
    n = len(actual)
    rng = np.random.default_rng(config["seed"])
    draws = rng.integers(n, size=(config["draws"], n))
    gru_sq = np.square(gru - actual)
    xgb_sq = np.square(xgb - actual)
    gru_penalty = nasa_penalties(np.broadcast_to(actual, gru.shape), gru)
    xgb_penalty = nasa_penalties(np.broadcast_to(actual, xgb.shape), xgb)
    rmse_draw = (np.sqrt(gru_sq[:, draws].mean(axis=2)) - np.sqrt(xgb_sq[:, draws].mean(axis=2))).mean(axis=0)
    score_draw = (gru_penalty - xgb_penalty)[:, draws].sum(axis=2).mean(axis=0)
    alpha = (1 - config["confidence"]) / 2
    metrics = {RMSE: ((np.sqrt(gru_sq.mean(axis=1)) - np.sqrt(xgb_sq.mean(axis=1))).mean(), rmse_draw),
               PHM08: ((gru_penalty - xgb_penalty).sum(axis=1).mean(), score_draw)}
    results = {}
    for name, (estimate, samples) in metrics.items():
        lower, upper = np.quantile(samples, [alpha, 1 - alpha])
        results[name] = {"gru_minus_xgboost": float(estimate), "lower": float(lower), "upper": float(upper),
                         "includes_zero": bool(lower <= 0 <= upper)}
    return results, {RMSE: rmse_draw, PHM08: score_draw}


def conformal_radius(residuals, target):
    k = math.ceil((len(residuals) + 1) * target)
    if k > len(residuals):
        raise ValueError("Too few independent calibration engines for a finite conformal radius")
    return float(np.partition(np.abs(residuals), k - 1)[k - 1])


def evaluate_intervals(actual, prediction, radius):
    lower = np.maximum(0, prediction - radius)
    upper = prediction + radius
    inside = (lower <= actual) & (actual <= upper)
    return {"calibrated_radius_cycles": radius, "covered": int(inside.sum()), "total": len(actual),
            "empirical_coverage": float(inside.mean()), "mean_width_cycles": float((upper - lower).mean())}, lower, upper


def imminent_risk(prediction, residuals, lead):
    return (prediction[:, None] + residuals[None, :] <= lead).mean(axis=1)


def replacement_sweep(actual, risks, best_point_model, config):
    imminent = actual <= config["lead_cycles"]
    sweep = []
    for ratio in config["late_to_early_ratios"]:
        cutoff = 1 / (1 + ratio)
        policies = {}
        for name, risk in risks.items():
            replace = risk >= cutoff
            early = int((replace & ~imminent).sum())
            late = int((~replace & imminent).sum())
            policies[name] = {
                "replace_now": int(replace.sum()), "early_replacements": early, "missed_imminent": late,
                "cost": config["early_cost"] * (early + ratio * late),
            }
        minimum = min(p["cost"] for p in policies.values())
        for row in policies.values():
            row["cost_minus_age_baseline"] = row["cost"] - policies[AGE]["cost"]
            row["cost_minus_best_rmse_model"] = row["cost"] - policies[best_point_model]["cost"]
        sweep.append({"late_to_early_ratio": ratio, "risk_cutoff": cutoff, "policies": policies,
                      "lowest_test_cost": [name for name, row in policies.items() if row["cost"] == minimum]})
    return {"imminent_test_engines": int(imminent.sum()), "lowest_ensemble_rmse_model": best_point_model,
            "sweep": sweep}

import numpy as np
import pandas as pd
import pytest

from stage_b1_data import SensorNormalization, calibration_snapshots, split_engines
from stage_b1_metrics import AGE, PHM08, RMSE, conformal_radius, evaluate_intervals, imminent_risk, paired_bootstrap
from stage_b1_metrics import replacement_sweep
from train import COLUMNS


def test_engine_split_and_as_of_calibration_are_disjoint_and_reproducible():
    frame = pd.DataFrame([(e, c) for e in range(1, 11) for c in range(1, 11)], columns=["engine", "cycle"])
    split = {"seed": 42, "validation_fraction": .2, "calibration_fraction": .2}
    parts = split_engines(frame, split)
    ids = [set(p.engine) for p in parts.values()]
    assert [len(group) for group in ids] == [6, 2, 2]
    assert set.union(*ids) == set(frame.engine)
    prefixes, labels = calibration_snapshots(parts["calibration"], 942)
    assert all(10 - cycle == labels[engine] for engine, cycle in prefixes.groupby("engine").cycle.max().items())
    pd.testing.assert_frame_equal(calibration_snapshots(parts["calibration"], 942)[0], prefixes)


def test_condition_scalers_never_fit_on_shifted_held_out_sensors():
    dev = pd.DataFrame(np.zeros((60, len(COLUMNS))), columns=COLUMNS)
    dev["setting_1"] = np.repeat(np.arange(6) * 100., 10)
    dev["setting_2"] = dev.setting_1 * 2
    dev["setting_3"] = dev.setting_1 * 3
    dev["sensor_1"] = dev.setting_1 * 10 + np.tile(np.arange(10), 6)
    scaler = SensorNormalization(dev, 6, {"sensor_sd_floor": 1e-5, "condition_seed": 42, "condition_n_init": 10})
    counts = scaler.audit()["development_rows_by_condition"]
    assert counts == [10] * 6
    holdout = dev.assign(sensor_1=dev.sensor_1 + 25)
    assert np.allclose(scaler.normalize(dev).sensor_1.groupby(dev.setting_1).mean(), 0)
    assert (scaler.normalize(holdout).sensor_1 > 0).all()
    assert scaler.audit()["development_rows_by_condition"] == counts


def test_bootstrap_recomputes_rmse_in_matched_engine_draws():
    actual = np.array([10., 50., 100.])
    xgb = np.array([[13., 52., 95.], [14., 55., 96.]])
    gru = np.array([[10., 50., 100.], [11., 49., 101.]])
    config = {"seed": 6172, "draws": 12, "confidence": .95}
    stats, draws = paired_bootstrap(actual, gru, xgb, config)
    first = np.random.default_rng(6172).integers(3, size=(12, 3))[0]
    target = actual[first]
    expected = (np.sqrt(((gru[:, first] - target) ** 2).mean(axis=1))
                - np.sqrt(((xgb[:, first] - target) ** 2).mean(axis=1))).mean()
    assert draws[RMSE][0] == pytest.approx(expected)
    assert stats[RMSE]["upper"] < 0
    stats, _ = paired_bootstrap(actual, gru, gru, config)
    assert stats[RMSE]["includes_zero"] and stats[PHM08]["includes_zero"]


def test_conformal_uses_ceiling_order_statistic_and_inclusive_bounds():
    radius = conformal_radius(np.arange(1, 21), .90)
    assert radius == 19
    stats, lower, upper = evaluate_intervals(np.array([0, 34, 35]), np.array([1, 15, 15]), radius)
    np.testing.assert_array_equal(lower, [0, 0, 0])
    np.testing.assert_array_equal(upper, [20, 34, 34])
    assert stats["covered"] == 2
    with pytest.raises(ValueError, match="Too few"):
        conformal_radius(np.array([1.]), .90)


def test_replacement_cost_is_asymmetric_at_the_same_lead_time():
    actual = np.array([20., 21., 22.])
    risk = imminent_risk(np.array([20., 21., 30.]), np.array([-2., 0., 5.]), lead=20)
    np.testing.assert_allclose(risk, [2 / 3, 1 / 3, 0])
    config = {"lead_cycles": 20, "early_cost": 1, "late_to_early_ratios": [2, 10]}
    sweep = replacement_sweep(actual, {AGE: np.zeros(3), "gru": risk}, "gru", config)["sweep"]
    assert [row["policies"][AGE]["cost"] for row in sweep] == [2, 10]
    assert [row["policies"]["gru"]["cost"] for row in sweep] == [1, 1]
    assert sweep[1]["policies"]["gru"]["cost_minus_age_baseline"] == -9

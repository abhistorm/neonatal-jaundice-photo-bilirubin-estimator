import numpy as np
import pytest

from jaundice_bilirubin import evaluate, metrics
from jaundice_bilirubin.renderer import generate_dataset


# ---------------- metrics ---------------- #

def test_risk_band_boundaries():
    values = np.array([0.0, 4.99, 5.0, 9.99, 10.0, 14.99, 15.0, 25.0])
    assert metrics.risk_band(values).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]


def test_regression_metrics_perfect_prediction():
    y = np.array([2.0, 8.0, 14.0, 20.0])
    m = metrics.regression_metrics(y, y)
    assert m["mae"] == 0.0 and m["rmse"] == 0.0 and m["r2"] == 1.0
    assert m["within_2_mg_dl"] == 1.0 and m["bias"] == 0.0


def test_regression_metrics_known_values():
    y_true = np.array([10.0, 10.0, 10.0, 10.0])
    y_pred = np.array([11.0, 9.0, 13.0, 7.0])
    m = metrics.regression_metrics(y_true, y_pred)
    assert m["mae"] == pytest.approx(2.0)
    assert m["bias"] == pytest.approx(0.0)
    assert m["within_2_mg_dl"] == pytest.approx(0.5)


def test_band_metrics():
    y_true = np.array([2.0, 7.0, 12.0, 18.0])
    perfect = metrics.band_metrics(y_true, y_true)
    assert perfect["band_accuracy"] == 1.0
    shifted = metrics.band_metrics(y_true, y_true + 6.0)
    assert shifted["band_accuracy"] < 1.0
    assert shifted["within_one_band"] >= shifted["band_accuracy"]


def test_high_risk_metrics():
    y_true = np.array([16.0, 20.0, 5.0, 8.0])
    y_pred = np.array([17.0, 12.0, 4.0, 16.0])
    m = metrics.high_risk_metrics(y_true, y_pred)
    assert m["high_risk_sensitivity"] == pytest.approx(0.5)
    assert m["high_risk_specificity"] == pytest.approx(0.5)
    assert m["high_risk_n"] == 2


def test_slice_metrics_groups():
    y = np.arange(20, dtype=float)
    groups = np.array(["I"] * 10 + ["VI"] * 10)
    out = metrics.slice_metrics(y, y + 1.0, groups)
    assert set(out) == {"I", "VI"}
    assert out["I"]["mae"] == pytest.approx(1.0)
    assert out["VI"]["n"] == 10


# ---------------- splits / protocol ---------------- #

@pytest.fixture(scope="module")
def small_dataset():
    return generate_dataset(n_patients_per_group=30, photos_per_patient=4, seed=123)


def test_patient_split_disjoint_and_complete(small_dataset):
    splits = evaluate.patient_split(small_dataset, seed=7)
    train, val, test = splits["train"], splits["val"], splits["test"]
    assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)
    assert train | val | test == set(small_dataset.patients)
    assert len(train) > len(test) > len(val) > 0


def test_patient_split_stratified_by_group(small_dataset):
    splits = evaluate.patient_split(small_dataset, seed=7)
    for name in ("train", "val", "test"):
        groups = {small_dataset.patients[pid].skin_group for pid in splits[name]}
        assert groups == {"I", "II", "III", "IV", "V", "VI"}


def test_run_experiments_end_to_end_small(small_dataset):
    results, artefacts = evaluate.run_experiments(small_dataset, seed=7)
    main = results["experiment_a_main_test"]
    for name in evaluate.MODEL_NAMES:
        m = main[name]
        assert np.isfinite(m["mae"]) and m["mae"] < 8.0
        assert set(m["per_skin_group"]) == {"I", "II", "III", "IV", "V", "VI"}
    assert 0.0 <= main["risk_band_classifier"]["band_accuracy"] <= 1.0
    gen = results["experiment_b_generalisation"]
    assert set(gen) == {
        "held_out_skin_tones", "held_out_lighting",
        "both_shifts", "seen_distribution_control",
    }
    for slice_result in gen.values():
        assert np.isfinite(slice_result["calibrated_mlp"]["mae"])
    assert results["dataset"]["n_patients"] == 180
    test_a = artefacts["test_a"]
    assert len(artefacts["predictions_a"]["calibrated_mlp"]) == len(test_a.y)


def test_held_out_groups_constant():
    assert set(evaluate.HELD_OUT_SKIN_GROUPS) == {"III", "VI"}

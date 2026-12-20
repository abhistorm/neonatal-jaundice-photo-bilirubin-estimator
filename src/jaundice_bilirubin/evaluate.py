"""Experiment protocol: patient-disjoint splits and generalisation tests.

Two experiments are run on one generated pool of synthetic photos:

A. **Main (patient-disjoint)** — patients are split 60/15/25 into
   train/val/test, stratified by skin group; all skin groups and the three
   training lightings appear everywhere.  This yields the headline metrics
   and the per-skin-tone fairness table.

B. **Generalisation** — training excludes skin groups III and VI *and* the
   warm-tungsten lighting entirely.  The model is then evaluated on
   (i) held-out skin tones under seen lighting, (ii) seen skin tones under
   held-out lighting, and (iii) both shifts at once.  Test patients are
   disjoint from training patients in every slice.

Models compared in both: calibrated MLP (card white-balanced features),
uncalibrated MLP (raw features, same architecture), and the raw yellow/blue
ratio linear baseline.  A calibrated MLP classifier additionally predicts
the synthetic risk band directly.
"""

from __future__ import annotations

import numpy as np

from . import features as feat
from . import metrics
from .model import MLP, RatioBaseline, StandardScaler
from .renderer import HELD_OUT_LIGHTING, SKIN_GROUPS, TRAIN_LIGHTINGS, Dataset

HELD_OUT_SKIN_GROUPS = ("III", "VI")


def patient_split(
    dataset: Dataset, seed: int = 7, fractions=(0.60, 0.15, 0.25)
) -> dict[str, set[int]]:
    """Stratified (by skin group) patient-disjoint train/val/test split."""
    rng = np.random.default_rng(seed)
    splits: dict[str, set[int]] = {"train": set(), "val": set(), "test": set()}
    for group in SKIN_GROUPS:
        ids = [pid for pid, p in dataset.patients.items() if p.skin_group == group]
        ids = [ids[i] for i in rng.permutation(len(ids))]
        n = len(ids)
        n_train = int(round(fractions[0] * n))
        n_val = int(round(fractions[1] * n))
        splits["train"].update(ids[:n_train])
        splits["val"].update(ids[n_train : n_train + n_val])
        splits["test"].update(ids[n_train + n_val :])
    return splits


def _select(photos, patient_ids=None, groups=None, lightings=None):
    out = []
    for p in photos:
        if patient_ids is not None and p.patient_id not in patient_ids:
            continue
        if groups is not None and p.skin_group not in groups:
            continue
        if lightings is not None and p.lighting not in lightings:
            continue
        out.append(p)
    return out


class _Prepared:
    """Feature matrices for one photo subset (calibrated + raw + ratio)."""

    def __init__(self, photos):
        self.photos = photos
        self.y = np.array([p.bilirubin_mg_dl for p in photos])
        self.groups = np.array([p.skin_group for p in photos])
        self.lightings = np.array([p.lighting for p in photos])
        self.x_cal = feat.featurise_photos(photos, calibrated=True)
        self.x_raw = feat.featurise_photos(photos, calibrated=False)
        self.ratio = np.array([feat.yellow_blue_ratio(p.image) for p in photos])


def _train_mlp_regressor(x_train, y_train, x_val, y_val, seed):
    scaler = StandardScaler().fit(x_train)
    y_mean, y_std = float(y_train.mean()), float(y_train.std())
    model = MLP(x_train.shape[1], (64, 32), 1, task="regression", seed=seed)
    model.fit(
        scaler.transform(x_train),
        (y_train - y_mean) / y_std,
        scaler.transform(x_val),
        (y_val - y_mean) / y_std,
        epochs=200,
        batch_size=64,
        lr=3e-3,
        patience=30,
        seed=seed,
    )

    def predict(x):
        return np.clip(model.predict(scaler.transform(x)) * y_std + y_mean, 0.0, 30.0)

    return predict, model, scaler, (y_mean, y_std)


def _train_all(train: _Prepared, val: _Prepared, seed: int = 0) -> dict:
    """Train calibrated MLP, uncalibrated MLP and the ratio baseline."""
    cal_predict, cal_model, cal_scaler, y_stats = _train_mlp_regressor(
        train.x_cal, train.y, val.x_cal, val.y, seed
    )
    raw_predict, raw_model, _, _ = _train_mlp_regressor(
        train.x_raw, train.y, val.x_raw, val.y, seed + 1
    )
    ratio_model = RatioBaseline().fit(train.ratio, train.y)

    # Direct risk-band classifier on calibrated features.
    clf_scaler = StandardScaler().fit(train.x_cal)
    classifier = MLP(train.x_cal.shape[1], (64, 32), 4, task="classification", seed=seed + 2)
    classifier.fit(
        clf_scaler.transform(train.x_cal),
        metrics.risk_band(train.y),
        clf_scaler.transform(val.x_cal),
        metrics.risk_band(val.y),
        epochs=200,
        batch_size=64,
        lr=3e-3,
        patience=30,
        seed=seed + 2,
    )

    return {
        "calibrated_mlp": lambda d: cal_predict(d.x_cal),
        "uncalibrated_mlp": lambda d: raw_predict(d.x_raw),
        "ratio_baseline": lambda d: np.clip(ratio_model.predict(d.ratio), 0.0, 30.0),
        "_classifier": lambda d: classifier.predict(clf_scaler.transform(d.x_cal)),
        "_cal_model": cal_model,
        "_cal_scaler": cal_scaler,
        "_y_stats": y_stats,
        "_histories": {
            "calibrated_mlp": cal_model.history,
            "uncalibrated_mlp": raw_model.history,
            "classifier": classifier.history,
        },
    }


MODEL_NAMES = ("calibrated_mlp", "uncalibrated_mlp", "ratio_baseline")


def _evaluate_slice(models: dict, data: _Prepared) -> dict:
    out = {}
    for name in MODEL_NAMES:
        pred = models[name](data)
        out[name] = metrics.full_metrics(data.y, pred)
        out[name]["per_skin_group"] = metrics.slice_metrics(data.y, pred, data.groups)
        out[name]["per_lighting"] = metrics.slice_metrics(data.y, pred, data.lightings)
    # Direct classifier vs band derived from the calibrated regressor.
    true_band = metrics.risk_band(data.y)
    clf_band = models["_classifier"](data)
    reg_band = metrics.risk_band(models["calibrated_mlp"](data))
    out["risk_band_classifier"] = {
        "band_accuracy": float(np.mean(clf_band == true_band)),
        "within_one_band": float(np.mean(np.abs(clf_band - true_band) <= 1)),
        "regressor_derived_band_accuracy": float(np.mean(reg_band == true_band)),
    }
    return out


def run_experiments(dataset: Dataset, seed: int = 7) -> tuple[dict, dict]:
    """Run experiments A and B; return (results, artefacts-for-plotting)."""
    splits = patient_split(dataset, seed=seed)
    photos = dataset.photos

    # ---- Experiment A: patient-disjoint, seen lightings only ---------- #
    train_a = _Prepared(_select(photos, splits["train"], lightings=TRAIN_LIGHTINGS))
    val_a = _Prepared(_select(photos, splits["val"], lightings=TRAIN_LIGHTINGS))
    test_a = _Prepared(_select(photos, splits["test"], lightings=TRAIN_LIGHTINGS))
    models_a = _train_all(train_a, val_a, seed=seed)
    results_a = _evaluate_slice(models_a, test_a)
    # Same trained models, unseen lighting (quick robustness probe).
    test_a_warm = _Prepared(
        _select(photos, splits["test"], lightings=(HELD_OUT_LIGHTING,))
    )
    results_a_warm = _evaluate_slice(models_a, test_a_warm)

    # ---- Experiment B: held-out skin tones + held-out lighting -------- #
    seen_groups = tuple(g for g in SKIN_GROUPS if g not in HELD_OUT_SKIN_GROUPS)
    train_b = _Prepared(
        _select(photos, splits["train"], groups=seen_groups, lightings=TRAIN_LIGHTINGS)
    )
    val_b = _Prepared(
        _select(photos, splits["val"], groups=seen_groups, lightings=TRAIN_LIGHTINGS)
    )
    models_b = _train_all(train_b, val_b, seed=seed + 100)
    slices_b = {
        "held_out_skin_tones": _Prepared(
            _select(photos, splits["test"], groups=HELD_OUT_SKIN_GROUPS, lightings=TRAIN_LIGHTINGS)
        ),
        "held_out_lighting": _Prepared(
            _select(photos, splits["test"], groups=seen_groups, lightings=(HELD_OUT_LIGHTING,))
        ),
        "both_shifts": _Prepared(
            _select(
                photos, splits["test"],
                groups=HELD_OUT_SKIN_GROUPS, lightings=(HELD_OUT_LIGHTING,),
            )
        ),
        "seen_distribution_control": _Prepared(
            _select(photos, splits["test"], groups=seen_groups, lightings=TRAIN_LIGHTINGS)
        ),
    }
    results_b = {name: _evaluate_slice(models_b, data) for name, data in slices_b.items()}

    results = {
        "dataset": {
            "n_patients": len(dataset.patients),
            "n_photos": len(photos),
            "skin_groups": list(SKIN_GROUPS),
            "train_lightings": list(TRAIN_LIGHTINGS),
            "held_out_lighting": HELD_OUT_LIGHTING,
            "held_out_skin_groups_experiment_b": list(HELD_OUT_SKIN_GROUPS),
            "split_patients": {k: len(v) for k, v in splits.items()},
            "experiment_a_sizes": {
                "train": len(train_a.photos), "val": len(val_a.photos),
                "test": len(test_a.photos), "test_warm_lighting": len(test_a_warm.photos),
            },
            "experiment_b_sizes": {
                "train": len(train_b.photos), "val": len(val_b.photos),
                **{k: len(v.photos) for k, v in slices_b.items()},
            },
        },
        "experiment_a_main_test": results_a,
        "experiment_a_unseen_warm_lighting": results_a_warm,
        "experiment_b_generalisation": results_b,
    }
    artefacts = {
        "test_a": test_a,
        "models_a": models_a,
        "predictions_a": {name: models_a[name](test_a) for name in MODEL_NAMES},
        "histories": models_a["_histories"],
    }
    return results, artefacts

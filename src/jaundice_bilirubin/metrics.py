"""Evaluation metrics and synthetic risk bands.

Risk bands here are *synthetic* reporting bands for this simulator only.
Real neonatal jaundice management thresholds depend on age in hours,
gestational age and clinical risk factors (e.g. AAP / Bhutani nomograms);
nothing in this file is a clinical threshold.
"""

from __future__ import annotations

import numpy as np

# (lower bound inclusive, label) — synthetic bands, mg/dL.
RISK_BANDS = (
    (0.0, "low (<5)"),
    (5.0, "mild (5-10)"),
    (10.0, "moderate (10-15)"),
    (15.0, "high (>=15)"),
)
HIGH_RISK_THRESHOLD = 15.0


def risk_band(bilirubin_mg_dl: np.ndarray | float) -> np.ndarray:
    """Map bilirubin value(s) to band indices 0..3."""
    values = np.asarray(bilirubin_mg_dl, dtype=float)
    bounds = np.array([b for b, _ in RISK_BANDS[1:]])
    return np.digitize(values, bounds)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """MAE / RMSE / R2 / bias / within-tolerance rates for one slice."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "n": int(len(y_true)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "bias": float(np.mean(err)),
        "within_2_mg_dl": float(np.mean(np.abs(err) <= 2.0)),
        "within_3_mg_dl": float(np.mean(np.abs(err) <= 3.0)),
    }


def band_metrics(y_true: np.ndarray, y_pred_bilirubin: np.ndarray) -> dict:
    """Risk-band accuracy derived from a bilirubin prediction."""
    true_band = risk_band(y_true)
    pred_band = risk_band(np.clip(y_pred_bilirubin, 0.0, None))
    return {
        "band_accuracy": float(np.mean(true_band == pred_band)),
        "within_one_band": float(np.mean(np.abs(true_band - pred_band) <= 1)),
    }


def high_risk_metrics(y_true: np.ndarray, y_pred_bilirubin: np.ndarray) -> dict:
    """Sensitivity / specificity for the synthetic high band (>=15 mg/dL)."""
    true_high = np.asarray(y_true) >= HIGH_RISK_THRESHOLD
    pred_high = np.asarray(y_pred_bilirubin) >= HIGH_RISK_THRESHOLD
    tp = int(np.sum(true_high & pred_high))
    fn = int(np.sum(true_high & ~pred_high))
    tn = int(np.sum(~true_high & ~pred_high))
    fp = int(np.sum(~true_high & pred_high))
    return {
        "high_risk_sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "high_risk_specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "high_risk_n": int(tp + fn),
    }


def full_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """All headline metrics for one model on one evaluation slice."""
    out = regression_metrics(y_true, y_pred)
    out.update(band_metrics(y_true, y_pred))
    out.update(high_risk_metrics(y_true, y_pred))
    return out


def slice_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray
) -> dict[str, dict]:
    """Per-group regression metrics (fairness / lighting slices)."""
    result = {}
    for group in sorted(set(groups.tolist())):
        mask = groups == group
        if mask.sum() >= 5:
            result[str(group)] = regression_metrics(y_true[mask], y_pred[mask])
    return result

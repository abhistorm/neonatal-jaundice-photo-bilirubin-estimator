#!/usr/bin/env python3
"""Full pipeline: generate data, train, evaluate, save results + figures.

Writes:
  results/results.json          all metrics (experiments A and B)
  results/calibrated_mlp.npz    trained calibrated MLP weights
  docs/images/sample_photos_grid.png
  docs/images/predicted_vs_true.png
  docs/images/per_skin_tone_mae.png
  docs/images/training_curves.png

Synthetic data only — NOT a medical device.
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from jaundice_bilirubin import evaluate  # noqa: E402
from jaundice_bilirubin.renderer import (  # noqa: E402
    SKIN_GROUPS,
    Patient,
    generate_dataset,
    render_photo,
)

ROOT = os.path.join(os.path.dirname(__file__), "..")
IMG_DIR = os.path.join(ROOT, "docs", "images")
RESULTS_DIR = os.path.join(ROOT, "results")


def figure_sample_grid() -> None:
    """Rendered photos: rows = skin groups, columns = bilirubin levels."""
    rng = np.random.default_rng(123)
    levels = [2.0, 8.0, 14.0, 20.0]
    fig, axes = plt.subplots(len(SKIN_GROUPS), len(levels), figsize=(8, 10))
    for row, group in enumerate(SKIN_GROUPS):
        patient = Patient.sample(1000 + row, group, rng)
        for col, level in enumerate(levels):
            photo = render_photo(patient, level, "daylight", rng)
            ax = axes[row, col]
            ax.imshow(photo.image)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"{level:.0f} mg/dL", fontsize=10)
            if col == 0:
                ax.set_ylabel(f"Group {group}", fontsize=10)
    fig.suptitle(
        "Synthetic newborn skin photos (daylight) with calibration card\n"
        "rows: skin-tone group, columns: true bilirubin",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(IMG_DIR, "sample_photos_grid.png"), dpi=150)
    plt.close(fig)


def figure_predicted_vs_true(test, predictions) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    panels = [
        ("calibrated_mlp", "Calibrated MLP (card white-balanced)"),
        ("ratio_baseline", "Raw yellow/blue ratio baseline"),
    ]
    for ax, (name, title) in zip(axes, panels):
        pred = predictions[name]
        for group in SKIN_GROUPS:
            mask = test.groups == group
            ax.scatter(test.y[mask], pred[mask], s=10, alpha=0.55, label=f"Group {group}")
        ax.plot([0, 25], [0, 25], "k--", lw=1)
        ax.fill_between([0, 25], [-2, 23], [2, 27], color="grey", alpha=0.12,
                        label="+/-2 mg/dL")
        mae = float(np.mean(np.abs(pred - test.y)))
        ax.set_title(f"{title}\nMAE {mae:.2f} mg/dL (n={len(test.y)})", fontsize=11)
        ax.set_xlabel("True bilirubin (mg/dL)")
        ax.set_xlim(0, 25)
        ax.set_ylim(0, 25)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Predicted bilirubin (mg/dL)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Predicted vs true bilirubin — main patient-disjoint test (synthetic)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(IMG_DIR, "predicted_vs_true.png"), dpi=150)
    plt.close(fig)


def figure_per_skin_tone(results) -> None:
    main = results["experiment_a_main_test"]
    labels = {
        "calibrated_mlp": "Calibrated MLP",
        "uncalibrated_mlp": "Uncalibrated MLP",
        "ratio_baseline": "Ratio baseline",
    }
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(SKIN_GROUPS))
    width = 0.26
    for i, (name, label) in enumerate(labels.items()):
        maes = [main[name]["per_skin_group"][g]["mae"] for g in SKIN_GROUPS]
        bars = ax.bar(x + (i - 1) * width, maes, width, label=label)
        for bar, value in zip(bars, maes):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.05,
                    f"{value:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Group {g}" for g in SKIN_GROUPS])
    ax.set_ylabel("MAE (mg/dL)")
    ax.set_title("Per-skin-tone MAE — main patient-disjoint test (synthetic)\n"
                 "lower is better; fairness slice", fontsize=12)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, "per_skin_tone_mae.png"), dpi=150)
    plt.close(fig)


def figure_training_curves(histories) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, label in [("calibrated_mlp", "Calibrated MLP"),
                        ("uncalibrated_mlp", "Uncalibrated MLP")]:
        hist = histories[name]
        axes[0].plot(hist["train_loss"], label=label)
        # val_metric is MAE in standardised-target units; label honestly.
        axes[1].plot(hist["val_metric"], label=label)
    axes[0].set_title("Training loss (MSE, standardised target)")
    axes[0].set_xlabel("Epoch")
    axes[1].set_title("Validation MAE (standardised-target units)")
    axes[1].set_xlabel("Epoch")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("MLP training curves (early stopping restores best-validation weights)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(IMG_DIR, "training_curves.png"), dpi=150)
    plt.close(fig)


def main() -> int:
    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("Generating synthetic dataset...")
    dataset = generate_dataset(n_patients_per_group=250, photos_per_patient=4, seed=20261220)
    print(f"  {len(dataset.patients)} patients, {len(dataset.photos)} photos")
    print("Training + evaluating (experiments A and B)...")
    results, artefacts = evaluate.run_experiments(dataset, seed=7)

    with open(os.path.join(RESULTS_DIR, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    artefacts["models_a"]["_cal_model"].save(
        os.path.join(RESULTS_DIR, "calibrated_mlp.npz")
    )

    print("Writing figures...")
    figure_sample_grid()
    figure_predicted_vs_true(artefacts["test_a"], artefacts["predictions_a"])
    figure_per_skin_tone(results)
    figure_training_curves(artefacts["histories"])

    main_res = results["experiment_a_main_test"]
    for name in evaluate.MODEL_NAMES:
        m = main_res[name]
        print(
            f"{name:18s} MAE {m['mae']:.3f}  RMSE {m['rmse']:.3f}  R2 {m['r2']:.3f}  "
            f"band {m['band_accuracy']:.3f}  within2 {m['within_2_mg_dl']:.3f}"
        )
    print("Done. Synthetic data only — NOT a medical device.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

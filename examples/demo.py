#!/usr/bin/env python3
"""Minimal end-to-end example: render synthetic photos, train, score one.

Synthetic data only — NOT a medical device.
Run from the repository root:  python3 examples/demo.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from jaundice_bilirubin import evaluate, features, metrics  # noqa: E402
from jaundice_bilirubin.renderer import Patient, generate_dataset, render_photo  # noqa: E402


def main() -> None:
    dataset = generate_dataset(n_patients_per_group=120, photos_per_patient=4, seed=99)
    results, artefacts = evaluate.run_experiments(dataset, seed=3)
    main_res = results["experiment_a_main_test"]["calibrated_mlp"]
    print(
        f"Calibrated MLP main test: MAE {main_res['mae']:.2f} mg/dL, "
        f"R2 {main_res['r2']:.3f}, band accuracy {main_res['band_accuracy']:.3f}"
    )

    rng = np.random.default_rng(42)
    patient = Patient.sample(999999, "IV", rng)
    photo = render_photo(patient, 14.0, "warm_tungsten", rng)

    class OnePhoto:
        x_cal = features.featurise_photos([photo], calibrated=True)

    estimate = float(artefacts["models_a"]["calibrated_mlp"](OnePhoto())[0])
    band = metrics.RISK_BANDS[int(metrics.risk_band(estimate))][1]
    print(f"Demo photo (group IV, warm light): true 14.0 mg/dL, "
          f"estimated {estimate:.2f} mg/dL, band {band}")
    print("Synthetic simulator only — NOT a medical device.")


if __name__ == "__main__":
    main()

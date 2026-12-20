"""Command-line interface.

Examples
--------
Render + score one synthetic photo (trains a small model on the fly)::

    python -m jaundice_bilirubin.cli demo --bilirubin 14 --skin-group IV \
        --lighting warm_tungsten

Run the full experiment protocol and write ``results/results.json``::

    python -m jaundice_bilirubin.cli run --out results/results.json

Synthetic data only — NOT a medical device.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import evaluate, features, metrics
from .renderer import LIGHTINGS, SKIN_GROUPS, Patient, generate_dataset, render_photo


def _cmd_demo(args: argparse.Namespace) -> int:
    print("Generating synthetic pool and training calibrated MLP (synthetic data only)...")
    dataset = generate_dataset(n_patients_per_group=120, photos_per_patient=4, seed=99)
    results, artefacts = evaluate.run_experiments(dataset, seed=3)
    main = results["experiment_a_main_test"]["calibrated_mlp"]
    print(
        f"Main test (patient-disjoint): MAE {main['mae']:.2f} mg/dL, "
        f"R2 {main['r2']:.3f}, band accuracy {main['band_accuracy']:.3f}"
    )

    rng = np.random.default_rng(args.seed)
    patient = Patient.sample(999999, args.skin_group, rng)
    photo = render_photo(patient, args.bilirubin, args.lighting, rng)
    predict = artefacts["models_a"]["calibrated_mlp"]

    class _One:
        x_cal = features.featurise_photos([photo], calibrated=True)

    estimate = float(predict(_One())[0])
    band = metrics.RISK_BANDS[int(metrics.risk_band(estimate))][1]
    true_band = metrics.RISK_BANDS[int(metrics.risk_band(args.bilirubin))][1]
    print(
        f"Demo photo: skin group {args.skin_group}, lighting {args.lighting}, "
        f"true bilirubin {args.bilirubin:.1f} mg/dL (band {true_band})"
    )
    print(f"Estimated bilirubin: {estimate:.2f} mg/dL (band {band})")
    print("Reminder: synthetic simulator, NOT a medical device.")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    dataset = generate_dataset(
        n_patients_per_group=args.patients_per_group,
        photos_per_patient=args.photos_per_patient,
        seed=args.seed,
    )
    results, _ = evaluate.run_experiments(dataset, seed=7)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    main = results["experiment_a_main_test"]
    for name in evaluate.MODEL_NAMES:
        m = main[name]
        print(
            f"{name:18s} MAE {m['mae']:.3f} mg/dL  R2 {m['r2']:.3f}  "
            f"band acc {m['band_accuracy']:.3f}  within2 {m['within_2_mg_dl']:.3f}"
        )
    print(f"Wrote {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="render and score one synthetic photo")
    demo.add_argument("--bilirubin", type=float, default=14.0)
    demo.add_argument("--skin-group", choices=SKIN_GROUPS, default="IV")
    demo.add_argument("--lighting", choices=sorted(LIGHTINGS), default="daylight")
    demo.add_argument("--seed", type=int, default=42)
    demo.set_defaults(func=_cmd_demo)

    run = sub.add_parser("run", help="run the full experiment protocol")
    run.add_argument("--out", default="results/results.json")
    run.add_argument("--patients-per-group", type=int, default=250)
    run.add_argument("--photos-per-patient", type=int, default=4)
    run.add_argument("--seed", type=int, default=20261220)
    run.set_defaults(func=_cmd_run)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

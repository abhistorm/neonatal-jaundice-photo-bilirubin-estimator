"""Synthetic neonatal-jaundice photo bilirubin estimator.

Procedural renderer + calibration-card colour features + from-scratch NumPy
MLP.  Synthetic data only — NOT a medical device.
"""

from .renderer import LIGHTINGS, SKIN_GROUPS, Patient, generate_dataset, render_photo

__all__ = ["LIGHTINGS", "SKIN_GROUPS", "Patient", "generate_dataset", "render_photo"]
__version__ = "1.0.0"

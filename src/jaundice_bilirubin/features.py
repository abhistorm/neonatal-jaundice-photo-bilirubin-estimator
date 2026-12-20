"""Colour-feature extraction with calibration-card white balancing.

For every photo we compute the mean skin colour and the mean colour of each
calibration-card patch.  The *calibrated* feature set first estimates a
diagonal (von Kries) illuminant correction from the white and grey patches —
least squares per channel against their known reference colours — and applies
it to the skin colour.  The *uncalibrated* feature set uses the raw skin
colour exactly as photographed.  Both sets then derive the same descriptors
(linear RGB, sRGB, Lab, chromaticity, channel ratios, yellowness indices),
so the calibrated-vs-uncalibrated comparison isolates the value of the card.
"""

from __future__ import annotations

import numpy as np

from . import colour
from .renderer import CARD_REFERENCE_LINEAR, SKIN_ROI, card_patch_rects

FEATURE_NAMES = (
    "lin_r", "lin_g", "lin_b",
    "srgb_r", "srgb_g", "srgb_b",
    "lab_l", "lab_a", "lab_b",
    "chrom_r", "chrom_g", "chrom_b",
    "ratio_r_b", "ratio_g_b", "ratio_r_g",
    "yellow_index", "blue_fraction", "b_over_l", "a_over_b",
)
N_FEATURES = len(FEATURE_NAMES)


def mean_skin_srgb(image: np.ndarray) -> np.ndarray:
    """Mean sRGB colour over the skin region of interest."""
    roi = image[SKIN_ROI]
    return roi.reshape(-1, 3).mean(axis=0)


def mean_patch_srgb(image: np.ndarray) -> np.ndarray:
    """Mean sRGB colour of each of the six calibration patches, shape (6, 3)."""
    patches = []
    for rows, cols in card_patch_rects(image.shape[0]):
        patches.append(image[rows, cols].reshape(-1, 3).mean(axis=0))
    return np.array(patches)


def estimate_white_balance_gains(patch_srgb: np.ndarray) -> np.ndarray:
    """Diagonal von Kries gains from the white + grey patches.

    Per channel, gain = sum(ref * obs) / sum(obs^2) over the two neutral
    patches (linear RGB), i.e. the least-squares scalar mapping observed
    neutral colours onto their known references.
    """
    obs = colour.srgb_to_linear(patch_srgb[:2])  # white, grey
    ref = CARD_REFERENCE_LINEAR[:2]
    gains = (ref * obs).sum(axis=0) / np.maximum((obs**2).sum(axis=0), 1e-12)
    return np.clip(gains, 0.4, 2.5)


def describe_colour(linear_rgb: np.ndarray) -> np.ndarray:
    """Fixed-length descriptor vector for one linear-RGB skin colour."""
    linear = np.clip(np.asarray(linear_rgb, dtype=float), 1e-6, None)
    srgb = colour.linear_to_srgb(linear)
    lab = colour.linear_rgb_to_lab(linear)
    total = linear.sum()
    chrom = linear / total
    r, g, b = linear
    # Ratios are clipped: when the blue channel approaches zero (dark skin,
    # high bilirubin, warm light) raw ratios explode and would dominate
    # feature standardisation.
    yellow_index = min(0.5 * (r + g) / b, 40.0)
    features = np.array(
        [
            r, g, b,
            srgb[0], srgb[1], srgb[2],
            lab[0] / 100.0, lab[1] / 50.0, lab[2] / 50.0,
            chrom[0], chrom[1], chrom[2],
            min(r / b, 40.0), min(g / b, 40.0), min(r / g, 40.0),
            yellow_index, b / total, lab[2] / max(lab[0], 1.0),
            lab[1] / (abs(lab[2]) + 5.0),
        ],
        dtype=float,
    )
    assert features.shape == (N_FEATURES,)
    return features


def extract_features(image: np.ndarray, calibrated: bool) -> np.ndarray:
    """Feature vector for one photo, with or without card calibration."""
    skin_linear = colour.srgb_to_linear(mean_skin_srgb(image))
    if calibrated:
        gains = estimate_white_balance_gains(mean_patch_srgb(image))
        skin_linear = skin_linear * gains
    return describe_colour(skin_linear)


def yellow_blue_ratio(image: np.ndarray) -> float:
    """Raw (uncalibrated) yellow/blue ratio used by the simple baseline."""
    skin_linear = np.clip(colour.srgb_to_linear(mean_skin_srgb(image)), 1e-6, None)
    return float(0.5 * (skin_linear[0] + skin_linear[1]) / skin_linear[2])


def featurise_photos(photos, calibrated: bool) -> np.ndarray:
    """Stack feature vectors for a list of photos, shape (n, N_FEATURES)."""
    return np.stack([extract_features(p.image, calibrated) for p in photos])

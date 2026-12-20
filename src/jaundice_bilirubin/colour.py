"""Colour-space conversions implemented from scratch (sRGB / CIE XYZ / CIE Lab).

Only NumPy is used.  All functions accept arrays whose last axis is the
3-channel colour axis, so they work for a single colour ``(3,)`` as well as
whole images ``(H, W, 3)``.

Conventions
-----------
* sRGB values are gamma-encoded floats in ``[0, 1]``.
* "Linear RGB" is linear-light sRGB primaries (gamma removed).
* XYZ and Lab use the CIE D65 reference white.
"""

from __future__ import annotations

import numpy as np

# CIE D65 reference white (2-degree observer), Y normalised to 1.
D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=float)

# Linear sRGB -> CIE XYZ (D65).
_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=float,
)
_XYZ_TO_RGB = np.linalg.inv(_RGB_TO_XYZ)


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Gamma-decode sRGB values in [0, 1] to linear-light RGB."""
    c = np.clip(np.asarray(srgb, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Gamma-encode linear-light RGB to sRGB values in [0, 1] (clipped)."""
    c = np.clip(np.asarray(linear, dtype=float), 0.0, None)
    encoded = np.where(
        c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055
    )
    return np.clip(encoded, 0.0, 1.0)


def linear_rgb_to_xyz(linear: np.ndarray) -> np.ndarray:
    """Convert linear sRGB to CIE XYZ (D65)."""
    return np.asarray(linear, dtype=float) @ _RGB_TO_XYZ.T


def xyz_to_linear_rgb(xyz: np.ndarray) -> np.ndarray:
    """Convert CIE XYZ (D65) to linear sRGB (may leave [0, 1] gamut)."""
    return np.asarray(xyz, dtype=float) @ _XYZ_TO_RGB.T


def _lab_f(t: np.ndarray) -> np.ndarray:
    delta = 6.0 / 29.0
    return np.where(t > delta**3, np.cbrt(t), t / (3.0 * delta**2) + 4.0 / 29.0)


def _lab_f_inv(f: np.ndarray) -> np.ndarray:
    delta = 6.0 / 29.0
    return np.where(f > delta, f**3, 3.0 * delta**2 * (f - 4.0 / 29.0))


def xyz_to_lab(xyz: np.ndarray) -> np.ndarray:
    """Convert CIE XYZ to CIE L*a*b* relative to the D65 white point."""
    xyz = np.asarray(xyz, dtype=float)
    f = _lab_f(xyz / D65_WHITE)
    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
    return np.stack(
        [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], axis=-1
    )


def lab_to_xyz(lab: np.ndarray) -> np.ndarray:
    """Convert CIE L*a*b* (D65) back to CIE XYZ."""
    lab = np.asarray(lab, dtype=float)
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    f = np.stack([fx, fy, fz], axis=-1)
    return _lab_f_inv(f) * D65_WHITE


def srgb_to_lab(srgb: np.ndarray) -> np.ndarray:
    """sRGB [0, 1] -> CIE Lab (D65)."""
    return xyz_to_lab(linear_rgb_to_xyz(srgb_to_linear(srgb)))


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """CIE Lab (D65) -> sRGB [0, 1] (out-of-gamut colours are clipped)."""
    return linear_to_srgb(xyz_to_linear_rgb(lab_to_xyz(lab)))


def lab_to_linear_rgb(lab: np.ndarray) -> np.ndarray:
    """CIE Lab (D65) -> linear sRGB (unclipped; may be slightly out of gamut)."""
    return xyz_to_linear_rgb(lab_to_xyz(lab))


def linear_rgb_to_lab(linear: np.ndarray) -> np.ndarray:
    """Linear sRGB -> CIE Lab (D65)."""
    return xyz_to_lab(linear_rgb_to_xyz(np.clip(linear, 0.0, None)))

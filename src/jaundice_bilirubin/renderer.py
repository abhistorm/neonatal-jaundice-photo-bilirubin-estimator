"""Procedural renderer for synthetic newborn skin photographs.

Every image is generated from an explicit generative model — there are no
real patient photographs anywhere in this project:

* A synthetic *patient* has a skin-tone group (I..VI, Fitzpatrick-style),
  an individual baseline skin colour in CIE Lab, a haemoglobin/redness
  offset, and an individual bilirubin colour-response coefficient.
* Bilirubin yellowing is applied in Lab space (b* rises strongly, L* falls
  slightly, a* falls slightly) plus a blue-absorption term in linear RGB,
  mimicking bilirubin's blue (~450 nm) absorption band.  The visible Lab
  shift is attenuated for darker skin groups — a synthetic modelling
  assumption, stated openly, reflecting that visual jaundice assessment is
  known to be harder on darker skin.
* Lighting varies by illuminant (daylight / cool LED / fluorescent / warm
  tungsten) with per-photo jitter in colour gains and intensity, a soft
  vignette, skin texture blotches and sensor noise.
* A colour-calibration card with six known reference patches sits in the
  bottom strip of every frame, so downstream code can white-balance the
  photograph exactly the way phone-based jaundice screening apps do.

This is a research/teaching simulator.  It is NOT a medical device and its
numbers must never be used for clinical decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import colour

IMAGE_SIZE = 64
CARD_TOP = 48  # rows [CARD_TOP:] hold the calibration card strip
SKIN_ROI = (slice(4, 44), slice(4, 60))  # rows, cols used for skin colour

SKIN_GROUPS = ("I", "II", "III", "IV", "V", "VI")

# Baseline (bilirubin = 0) mean skin colour per group, CIE Lab (D65).
# Synthetic values chosen to span a realistic newborn skin-tone range.
GROUP_BASE_LAB = {
    "I": np.array([72.0, 12.0, 14.0]),
    "II": np.array([66.0, 13.0, 16.0]),
    "III": np.array([60.0, 13.0, 18.0]),
    "IV": np.array([52.0, 14.0, 19.0]),
    "V": np.array([44.0, 13.0, 18.0]),
    "VI": np.array([36.0, 11.0, 15.0]),
}

# Fraction of the bilirubin Lab shift that remains visible per group
# (synthetic assumption; see module docstring).
GROUP_YELLOWING_VISIBILITY = {
    "I": 1.00,
    "II": 0.97,
    "III": 0.92,
    "IV": 0.86,
    "V": 0.78,
    "VI": 0.68,
}

# Illuminants as linear-RGB gains relative to neutral daylight, plus a
# nominal intensity.  Warm tungsten is the held-out lighting in the
# generalisation experiment.
LIGHTINGS = {
    "daylight": {"gains": np.array([1.00, 1.00, 1.00]), "intensity": 1.00},
    "cool_led": {"gains": np.array([0.92, 1.00, 1.12]), "intensity": 0.95},
    "fluorescent": {"gains": np.array([0.95, 1.08, 0.98]), "intensity": 0.90},
    "warm_tungsten": {"gains": np.array([1.18, 1.00, 0.72]), "intensity": 0.88},
}
TRAIN_LIGHTINGS = ("daylight", "cool_led", "fluorescent")
HELD_OUT_LIGHTING = "warm_tungsten"

# Calibration-card reference patches (gamma-encoded sRGB, known exactly).
CARD_PATCH_NAMES = ("white", "grey", "red", "green", "blue", "yellow")
CARD_REFERENCE_SRGB = np.array(
    [
        [0.95, 0.95, 0.95],
        [0.50, 0.50, 0.50],
        [0.75, 0.15, 0.12],
        [0.15, 0.60, 0.20],
        [0.12, 0.25, 0.75],
        [0.90, 0.75, 0.10],
    ]
)
CARD_REFERENCE_LINEAR = colour.srgb_to_linear(CARD_REFERENCE_SRGB)

# Bilirubin colour model coefficients (per mg/dL).
_DELTA_B_PER_MGDL = 1.55
_DELTA_L_PER_MGDL = -0.18
_DELTA_A_PER_MGDL = -0.05
_BLUE_ABSORPTION_PER_MGDL = 0.012
_GREEN_ABSORPTION_PER_MGDL = 0.002

EXPOSURE = 0.82  # global exposure so the white patch rarely clips


def card_patch_rects(size: int = IMAGE_SIZE) -> list[tuple[slice, slice]]:
    """Return (row_slice, col_slice) for each of the six card patches."""
    rects = []
    patch_w = size // 6
    for i in range(6):
        cols = slice(i * patch_w + 2, (i + 1) * patch_w - 2)
        rows = slice(CARD_TOP + 3, size - 3)
        rects.append((rows, cols))
    return rects


@dataclass
class Patient:
    """One synthetic newborn.  ``patient_id`` is the split unit."""

    patient_id: int
    skin_group: str
    base_lab: np.ndarray  # baseline skin colour at bilirubin 0
    response: float  # individual bilirubin colour-response multiplier

    @classmethod
    def sample(cls, patient_id: int, skin_group: str, rng: np.random.Generator) -> "Patient":
        base = GROUP_BASE_LAB[skin_group].copy()
        # Individual variation: melanin (L*), redness/haemoglobin (a*),
        # baseline yellowness (b*).  L* and b* offsets are mildly coupled.
        melanin = rng.normal(0.0, 2.6)
        base[0] += melanin
        base[1] += rng.normal(0.0, 2.2)
        base[2] += rng.normal(0.0, 2.2) - 0.25 * melanin
        response = float(np.exp(rng.normal(0.0, 0.15)))  # log-normal, median 1
        return cls(patient_id=patient_id, skin_group=skin_group, base_lab=base, response=response)


def skin_lab_at_bilirubin(patient: Patient, bilirubin_mg_dl: float) -> np.ndarray:
    """Skin colour in Lab for ``patient`` at a given bilirubin level."""
    visibility = GROUP_YELLOWING_VISIBILITY[patient.skin_group]
    lab = patient.base_lab.copy()
    lab[0] += _DELTA_L_PER_MGDL * bilirubin_mg_dl
    lab[1] += _DELTA_A_PER_MGDL * bilirubin_mg_dl
    lab[2] += _DELTA_B_PER_MGDL * bilirubin_mg_dl * patient.response * visibility
    return lab


def skin_linear_rgb(patient: Patient, bilirubin_mg_dl: float) -> np.ndarray:
    """Unlit skin colour in linear RGB, incl. blue-absorption term."""
    linear = colour.lab_to_linear_rgb(skin_lab_at_bilirubin(patient, bilirubin_mg_dl))
    linear = np.clip(linear, 0.0, None)
    linear[2] *= np.exp(-_BLUE_ABSORPTION_PER_MGDL * bilirubin_mg_dl * patient.response)
    linear[1] *= np.exp(-_GREEN_ABSORPTION_PER_MGDL * bilirubin_mg_dl * patient.response)
    return linear


def _texture_field(rng: np.random.Generator, size: int) -> np.ndarray:
    """Smooth low-frequency multiplicative skin-texture field around 1."""
    yy, xx = np.mgrid[0:size, 0:size].astype(float) / size
    field = np.zeros((size, size))
    for _ in range(5):
        fx, fy = rng.uniform(1.0, 4.0, size=2)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        field += np.sin(2.0 * np.pi * (fx * xx + fy * yy) + phase)
    field /= np.abs(field).max() + 1e-9
    return 1.0 + 0.035 * field


def _vignette(size: int, strength: float) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    cy = cx = (size - 1) / 2.0
    r2 = ((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * cy**2)
    return 1.0 - strength * r2


@dataclass
class Photo:
    image: np.ndarray  # (64, 64, 3) sRGB float in [0, 1]
    patient_id: int
    skin_group: str
    lighting: str
    bilirubin_mg_dl: float
    gains: np.ndarray = field(repr=False)  # true illuminant gains (for tests)


def render_photo(
    patient: Patient,
    bilirubin_mg_dl: float,
    lighting: str,
    rng: np.random.Generator,
) -> Photo:
    """Render one synthetic photo of ``patient`` under ``lighting``."""
    if lighting not in LIGHTINGS:
        raise ValueError(f"unknown lighting {lighting!r}; choose from {sorted(LIGHTINGS)}")
    if not (0.0 <= bilirubin_mg_dl <= 30.0):
        raise ValueError("bilirubin_mg_dl must lie in [0, 30]")

    spec = LIGHTINGS[lighting]
    gains = spec["gains"] * np.exp(rng.normal(0.0, 0.03, size=3))
    intensity = spec["intensity"] * float(np.exp(rng.normal(0.0, 0.08)))
    illuminant = gains * intensity * EXPOSURE

    size = IMAGE_SIZE
    linear_img = np.zeros((size, size, 3))

    # Skin region with per-photo lightness nuisance (sheen/hydration) and
    # smooth texture.
    lab = skin_lab_at_bilirubin(patient, bilirubin_mg_dl)
    lab = lab + np.array([rng.normal(0.0, 1.2), rng.normal(0.0, 0.7), rng.normal(0.0, 0.7)])
    skin_linear = np.clip(colour.lab_to_linear_rgb(lab), 0.0, None)
    skin_linear[2] *= np.exp(-_BLUE_ABSORPTION_PER_MGDL * bilirubin_mg_dl * patient.response)
    skin_linear[1] *= np.exp(-_GREEN_ABSORPTION_PER_MGDL * bilirubin_mg_dl * patient.response)
    texture = _texture_field(rng, size)
    linear_img[:CARD_TOP] = skin_linear[None, None, :] * texture[:CARD_TOP, :, None]

    # Calibration card strip: dark backing + six known patches.
    linear_img[CARD_TOP:] = colour.srgb_to_linear(np.array([0.12, 0.12, 0.12]))
    for (rows, cols), ref in zip(card_patch_rects(size), CARD_REFERENCE_LINEAR):
        linear_img[rows, cols] = ref[None, None, :]

    # Lighting, vignette, sensor noise, gamma encode.
    linear_img *= illuminant[None, None, :]
    linear_img *= _vignette(size, strength=float(rng.uniform(0.04, 0.14)))[:, :, None]
    image = colour.linear_to_srgb(linear_img)
    image = image + rng.normal(0.0, 0.008, size=image.shape)
    image = np.clip(image, 0.0, 1.0)

    return Photo(
        image=image,
        patient_id=patient.patient_id,
        skin_group=patient.skin_group,
        lighting=lighting,
        bilirubin_mg_dl=float(bilirubin_mg_dl),
        gains=illuminant,
    )


def sample_bilirubin(rng: np.random.Generator) -> float:
    """Draw a bilirubin level (mg/dL) covering the clinically interesting range.

    A mixture of a broad normal (typical nursery distribution) and a uniform
    component so high values are well represented for regression training.
    """
    if rng.random() < 0.55:
        value = rng.normal(8.0, 4.5)
    else:
        value = rng.uniform(0.5, 25.0)
    return float(np.clip(value, 0.3, 25.0))


@dataclass
class Dataset:
    """Rendered photos reduced to metadata; images kept only if requested."""

    photos: list[Photo]
    patients: dict[int, Patient]


def generate_dataset(
    n_patients_per_group: int = 250,
    photos_per_patient: int = 4,
    seed: int = 20261220,
) -> Dataset:
    """Generate the full synthetic pool (all skin groups x all lightings)."""
    rng = np.random.default_rng(seed)
    patients: dict[int, Patient] = {}
    photos: list[Photo] = []
    patient_id = 0
    lighting_names = list(LIGHTINGS)
    for group in SKIN_GROUPS:
        for _ in range(n_patients_per_group):
            patient = Patient.sample(patient_id, group, rng)
            patients[patient_id] = patient
            for _ in range(photos_per_patient):
                lighting = lighting_names[rng.integers(len(lighting_names))]
                photos.append(render_photo(patient, sample_bilirubin(rng), lighting, rng))
            patient_id += 1
    return Dataset(photos=photos, patients=patients)

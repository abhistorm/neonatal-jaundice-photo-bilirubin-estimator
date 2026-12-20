import numpy as np
import pytest

from jaundice_bilirubin import colour
from jaundice_bilirubin.renderer import (
    CARD_REFERENCE_SRGB,
    LIGHTINGS,
    SKIN_GROUPS,
    Patient,
    card_patch_rects,
    generate_dataset,
    render_photo,
    sample_bilirubin,
    skin_lab_at_bilirubin,
)


# ---------------- colour conversions ---------------- #

def test_srgb_linear_roundtrip():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, size=(50, 3))
    back = colour.linear_to_srgb(colour.srgb_to_linear(x))
    assert np.allclose(x, back, atol=1e-9)


def test_lab_roundtrip():
    rng = np.random.default_rng(1)
    x = rng.uniform(0.05, 0.95, size=(50, 3))
    back = colour.lab_to_srgb(colour.srgb_to_lab(x))
    assert np.allclose(x, back, atol=1e-6)


def test_white_lab_is_100_0_0():
    lab = colour.srgb_to_lab(np.array([1.0, 1.0, 1.0]))
    assert lab[0] == pytest.approx(100.0, abs=0.05)
    assert abs(lab[1]) < 0.05 and abs(lab[2]) < 0.05


def test_black_lab_is_zero():
    lab = colour.srgb_to_lab(np.zeros(3))
    assert np.allclose(lab, 0.0, atol=1e-6)


def test_yellow_has_positive_b_star():
    lab = colour.srgb_to_lab(np.array([0.9, 0.75, 0.1]))
    assert lab[2] > 40


def test_blue_has_negative_b_star():
    lab = colour.srgb_to_lab(np.array([0.12, 0.25, 0.75]))
    assert lab[2] < -30


# ---------------- renderer ---------------- #

def _patient(group="III", seed=5):
    return Patient.sample(1, group, np.random.default_rng(seed))


def test_render_shape_and_range():
    photo = render_photo(_patient(), 10.0, "daylight", np.random.default_rng(0))
    assert photo.image.shape == (64, 64, 3)
    assert photo.image.min() >= 0.0 and photo.image.max() <= 1.0


@pytest.mark.parametrize("lighting", sorted(LIGHTINGS))
def test_render_all_lightings(lighting):
    photo = render_photo(_patient(), 8.0, lighting, np.random.default_rng(2))
    assert np.isfinite(photo.image).all()
    assert photo.lighting == lighting


def test_unknown_lighting_rejected():
    with pytest.raises(ValueError):
        render_photo(_patient(), 8.0, "candlelight", np.random.default_rng(0))


def test_bilirubin_out_of_range_rejected():
    with pytest.raises(ValueError):
        render_photo(_patient(), 40.0, "daylight", np.random.default_rng(0))


def test_bilirubin_increases_b_star_monotonically():
    patient = _patient("II")
    b_values = [skin_lab_at_bilirubin(patient, level)[2] for level in (0, 5, 10, 15, 20)]
    assert all(b2 > b1 for b1, b2 in zip(b_values, b_values[1:]))


def test_bilirubin_decreases_lightness():
    patient = _patient("IV")
    assert skin_lab_at_bilirubin(patient, 20)[0] < skin_lab_at_bilirubin(patient, 0)[0]


def test_darker_groups_have_lower_baseline_lightness():
    lightness = []
    for group in SKIN_GROUPS:
        rng = np.random.default_rng(11)
        vals = [Patient.sample(i, group, rng).base_lab[0] for i in range(40)]
        lightness.append(np.mean(vals))
    assert all(a > b for a, b in zip(lightness, lightness[1:]))


def test_card_patches_present_and_distinct():
    photo = render_photo(_patient(), 5.0, "daylight", np.random.default_rng(3))
    means = []
    for rows, cols in card_patch_rects():
        means.append(photo.image[rows, cols].reshape(-1, 3).mean(axis=0))
    means = np.array(means)
    # White patch is brightest; patches are mutually distinct.
    assert means[0].mean() == means.mean(axis=1).max()
    for i in range(6):
        for j in range(i + 1, 6):
            assert np.linalg.norm(means[i] - means[j]) > 0.1
    assert CARD_REFERENCE_SRGB.shape == (6, 3)


def test_same_seed_same_photo():
    patient = _patient()
    a = render_photo(patient, 12.0, "cool_led", np.random.default_rng(9))
    b = render_photo(patient, 12.0, "cool_led", np.random.default_rng(9))
    assert np.allclose(a.image, b.image)


def test_warm_lighting_shifts_raw_colour():
    patient = _patient()
    daylight = render_photo(patient, 10.0, "daylight", np.random.default_rng(4))
    warm = render_photo(patient, 10.0, "warm_tungsten", np.random.default_rng(4))
    assert not np.allclose(daylight.image, warm.image, atol=0.02)


def test_sample_bilirubin_range_and_coverage():
    rng = np.random.default_rng(0)
    values = np.array([sample_bilirubin(rng) for _ in range(4000)])
    assert values.min() >= 0.3 and values.max() <= 25.0
    assert (values >= 15).mean() > 0.08  # high band represented
    assert (values < 5).mean() > 0.08


def test_generate_dataset_counts():
    dataset = generate_dataset(n_patients_per_group=5, photos_per_patient=3, seed=1)
    assert len(dataset.patients) == 30
    assert len(dataset.photos) == 90
    groups = {p.skin_group for p in dataset.photos}
    assert groups == set(SKIN_GROUPS)

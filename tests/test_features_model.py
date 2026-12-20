import numpy as np
import pytest

from jaundice_bilirubin import colour, features
from jaundice_bilirubin.model import MLP, RatioBaseline, StandardScaler
from jaundice_bilirubin.renderer import Patient, render_photo


def _photo(bilirubin=12.0, lighting="daylight", group="III", seed=6):
    patient = Patient.sample(7, group, np.random.default_rng(seed))
    return render_photo(patient, bilirubin, lighting, np.random.default_rng(seed + 1))


# ---------------- features ---------------- #

def test_feature_vector_shape_and_finite():
    photo = _photo()
    for calibrated in (True, False):
        vec = features.extract_features(photo.image, calibrated)
        assert vec.shape == (features.N_FEATURES,)
        assert np.isfinite(vec).all()
    assert len(features.FEATURE_NAMES) == features.N_FEATURES


def test_calibration_recovers_neutral_patches():
    # After applying estimated gains, white/grey patches should land close
    # to their references even under warm lighting.
    photo = _photo(lighting="warm_tungsten")
    patches = features.mean_patch_srgb(photo.image)
    gains = features.estimate_white_balance_gains(patches)
    corrected = colour.srgb_to_linear(patches[:2]) * gains
    reference = colour.srgb_to_linear(
        np.array([[0.95, 0.95, 0.95], [0.50, 0.50, 0.50]])
    )
    # Exposure factor remains, so compare chromaticity (channel ratios).
    assert np.allclose(
        corrected / corrected.mean(axis=1, keepdims=True),
        reference / reference.mean(axis=1, keepdims=True),
        atol=0.06,
    )


def test_calibrated_features_more_lighting_invariant_than_raw():
    patient = Patient.sample(3, "IV", np.random.default_rng(20))
    photos = [
        render_photo(patient, 12.0, lighting, np.random.default_rng(21))
        for lighting in ("daylight", "warm_tungsten")
    ]
    cal = [features.extract_features(p.image, True) for p in photos]
    raw = [features.extract_features(p.image, False) for p in photos]
    # Lab b* feature (index 8) should move less after calibration.
    assert abs(cal[0][8] - cal[1][8]) < abs(raw[0][8] - raw[1][8])


def test_yellow_blue_ratio_increases_with_bilirubin():
    patient = Patient.sample(4, "II", np.random.default_rng(30))
    ratios = []
    for level in (2.0, 10.0, 20.0):
        photo = render_photo(patient, level, "daylight", np.random.default_rng(31))
        ratios.append(features.yellow_blue_ratio(photo.image))
    assert ratios[0] < ratios[1] < ratios[2]


def test_describe_colour_yellow_vs_blue():
    yellow = features.describe_colour(colour.srgb_to_linear(np.array([0.9, 0.75, 0.1])))
    blue = features.describe_colour(colour.srgb_to_linear(np.array([0.12, 0.25, 0.75])))
    idx = features.FEATURE_NAMES.index("yellow_index")
    assert yellow[idx] > blue[idx]


# ---------------- scaler / baselines ---------------- #

def test_standard_scaler_zero_mean_unit_std():
    rng = np.random.default_rng(0)
    x = rng.normal(5, 3, size=(200, 4))
    z = StandardScaler().fit_transform(x)
    assert np.allclose(z.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(z.std(axis=0), 1, atol=1e-9)


def test_ratio_baseline_recovers_line():
    ratio = np.linspace(1, 5, 50)
    y = 3.0 * np.log(ratio) - 2.0  # baseline regresses on log-ratio
    model = RatioBaseline().fit(ratio, y)
    assert model.slope_ == pytest.approx(3.0, abs=1e-8)
    assert model.intercept_ == pytest.approx(-2.0, abs=1e-8)
    assert np.allclose(model.predict(ratio), y, atol=1e-8)


# ---------------- MLP ---------------- #

def test_mlp_regression_learns_smooth_function():
    rng = np.random.default_rng(0)
    x = rng.uniform(-2, 2, size=(600, 3))
    y = np.sin(x[:, 0]) + 0.5 * x[:, 1] ** 2 - x[:, 2]
    scaler = StandardScaler().fit(x)
    model = MLP(3, (32, 16), 1, task="regression", seed=0)
    model.fit(scaler.transform(x[:450]), y[:450],
              scaler.transform(x[450:]), y[450:], epochs=200, patience=40, seed=0)
    pred = model.predict(scaler.transform(x[450:]))
    assert np.mean(np.abs(pred - y[450:])) < 0.25


def test_mlp_classifier_learns_blobs():
    rng = np.random.default_rng(1)
    centres = np.array([[-2, -2], [2, -2], [0, 2.5]], dtype=float)
    x = np.vstack([c + rng.normal(0, 0.6, size=(150, 2)) for c in centres])
    y = np.repeat(np.arange(3), 150)
    order = rng.permutation(len(y))
    x, y = x[order], y[order]
    model = MLP(2, (32,), 3, task="classification", seed=0)
    model.fit(x[:350], y[:350], x[350:], y[350:], epochs=150, patience=40, seed=0)
    accuracy = np.mean(model.predict(x[350:]) == y[350:])
    assert accuracy > 0.9
    proba = model.predict_proba(x[350:])
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-9)


def test_mlp_gradient_check():
    rng = np.random.default_rng(2)
    model = MLP(4, (5,), 1, task="regression", seed=3, weight_decay=1e-4)
    x = rng.normal(size=(8, 4))
    y = rng.normal(size=8)
    _, grad_w, _ = model.loss_and_grads(x, y)
    eps = 1e-6
    for layer in range(len(model.weights)):
        w = model.weights[layer]
        for _ in range(6):
            i, j = rng.integers(w.shape[0]), rng.integers(w.shape[1])
            original = w[i, j]
            w[i, j] = original + eps
            loss_plus, _, _ = model.loss_and_grads(x, y)
            w[i, j] = original - eps
            loss_minus, _, _ = model.loss_and_grads(x, y)
            w[i, j] = original
            numeric = (loss_plus - loss_minus) / (2 * eps)
            assert numeric == pytest.approx(grad_w[layer][i, j], abs=1e-5)


def test_mlp_classifier_gradient_check():
    rng = np.random.default_rng(4)
    model = MLP(3, (4,), 3, task="classification", seed=5)
    x = rng.normal(size=(10, 3))
    y = rng.integers(0, 3, size=10)
    _, grad_w, _ = model.loss_and_grads(x, y)
    eps = 1e-6
    w = model.weights[0]
    i, j = 1, 2
    original = w[i, j]
    w[i, j] = original + eps
    loss_plus, _, _ = model.loss_and_grads(x, y)
    w[i, j] = original - eps
    loss_minus, _, _ = model.loss_and_grads(x, y)
    w[i, j] = original
    assert (loss_plus - loss_minus) / (2 * eps) == pytest.approx(grad_w[0][i, j], abs=1e-5)


def test_mlp_training_reduces_loss_and_records_history():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(200, 2))
    y = x[:, 0] - 2 * x[:, 1]
    model = MLP(2, (16,), 1, seed=0)
    model.fit(x, y, x, y, epochs=60, patience=60, seed=0)
    assert model.history["train_loss"][-1] < model.history["train_loss"][0]
    assert len(model.history["val_metric"]) >= 10


def test_mlp_save_load_roundtrip(tmp_path):
    model = MLP(5, (8, 4), 1, seed=7)
    x = np.random.default_rng(0).normal(size=(10, 5))
    before = model.predict(x)
    path = str(tmp_path / "model.npz")
    model.save(path)
    loaded = MLP.load(path)
    assert np.allclose(before, loaded.predict(x))


def test_mlp_rejects_unknown_task():
    with pytest.raises(ValueError):
        MLP(3, (4,), 1, task="clustering")

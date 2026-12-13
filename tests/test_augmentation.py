import numpy as np

from ecg_missing.augmentation import augment_batch, normalize_batch


def test_disabled_augmentation_is_clean_normalization():
    signals = np.random.default_rng(0).normal(size=(4, 720)).astype(np.float32)
    output = augment_batch(signals, np.random.default_rng(1), {"enabled": False})
    np.testing.assert_allclose(output, normalize_batch(signals))


def test_enabled_augmentation_is_deterministic_and_finite():
    signals = np.random.default_rng(0).normal(size=(8, 720)).astype(np.float32)
    config = {
        "enabled": True,
        "missing_probability": 1.0,
        "ratios": [0.2, 0.4],
        "positions": ["start", "middle", "end"],
        "imputations": ["mean", "linear"],
    }
    first = augment_batch(signals, np.random.default_rng(42), config)
    second = augment_batch(signals, np.random.default_rng(42), config)
    np.testing.assert_allclose(first, second)
    assert np.isfinite(first).all()
    assert not np.allclose(first, normalize_batch(signals))

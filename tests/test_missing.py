import numpy as np

from ecg_missing.missing import (
    build_mask,
    get_missing_span,
    impute_missing,
    inject_missing,
    normalize_signals,
)


def test_spans_have_expected_length_and_location():
    assert get_missing_span(100, 0.10, "start") == (0, 10)
    assert get_missing_span(100, 0.10, "middle") == (45, 55)
    assert get_missing_span(100, 0.10, "end") == (90, 100)


def test_linear_interpolation_restores_linear_signal():
    signal = np.linspace(0, 1, 20, dtype=np.float32)[None, :]
    masked, mask = inject_missing(signal, 0.2, "middle")
    filled = impute_missing(masked, mask, "linear")
    np.testing.assert_allclose(filled, signal, atol=1e-6)


def test_mean_imputation_has_no_nan():
    signal = np.arange(20, dtype=np.float32)[None, :]
    masked, mask = inject_missing(signal, 0.4, "start")
    filled = impute_missing(masked, mask, "mean")
    assert np.isfinite(filled).all()
    assert filled.shape == signal.shape


def test_normalization_uses_observed_values():
    signal = np.arange(10, dtype=np.float32)[None, :]
    mask = build_mask(10, 0.2, "end")
    masked, _ = inject_missing(signal, 0.2, "end")
    filled = impute_missing(masked, mask, "mean")
    normalized = normalize_signals(filled, observed_mask=mask)
    assert np.isfinite(normalized).all()
    assert abs(float(normalized[0, ~mask].mean())) < 1e-5

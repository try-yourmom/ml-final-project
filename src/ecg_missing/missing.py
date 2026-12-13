from __future__ import annotations

import numpy as np

VALID_POSITIONS = {"start", "middle", "end"}
VALID_IMPUTATIONS = {"mean", "linear"}


def get_missing_span(length: int, ratio: float, position: str) -> tuple[int, int]:
    """Return the half-open missing span for one continuous segment."""
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"Missing ratio must be in [0, 1], got {ratio}")
    if position not in VALID_POSITIONS:
        raise ValueError(f"Unknown position: {position}")
    if ratio == 0.0:
        return 0, 0
    missing_length = round(length * ratio)
    missing_length = max(1, min(length, missing_length))
    if position == "start":
        start = 0
    elif position == "end":
        start = length - missing_length
    else:
        start = (length - missing_length) // 2
    return start, start + missing_length


def build_mask(length: int, ratio: float, position: str) -> np.ndarray:
    mask = np.zeros(length, dtype=bool)
    start, stop = get_missing_span(length, ratio, position)
    mask[start:stop] = True
    return mask


def inject_missing(
    signals: np.ndarray,
    ratio: float,
    position: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return NaN-filled signals and the boolean missing mask."""
    if signals.ndim == 1:
        signals = signals[None, :]
    mask = build_mask(signals.shape[1], ratio, position)
    masked = signals.astype(np.float32, copy=True)
    masked[:, mask] = np.nan
    return masked, mask


def impute_missing(signals: np.ndarray, mask: np.ndarray, method: str) -> np.ndarray:
    """Impute one shared contiguous mask using mean or linear interpolation."""
    if method not in VALID_IMPUTATIONS:
        raise ValueError(f"Unknown imputation method: {method}")
    if signals.ndim == 1:
        signals = signals[None, :]
    if not mask.any():
        return signals.astype(np.float32, copy=True)

    observed_indices = np.flatnonzero(~mask)
    observed_values = signals[:, observed_indices]
    filled = signals.astype(np.float32, copy=True)

    if observed_indices.size == 0:
        filled[:, mask] = 0.0
        return filled

    if method == "mean":
        means = np.nanmean(observed_values, axis=1)
        filled[:, mask] = means[:, None]
    else:
        missing_indices = np.flatnonzero(mask)
        positions = np.searchsorted(observed_indices, missing_indices)
        left_positions = np.clip(positions - 1, 0, observed_indices.size - 1)
        right_positions = np.clip(positions, 0, observed_indices.size - 1)
        left_indices = observed_indices[left_positions]
        right_indices = observed_indices[right_positions]
        denominators = (right_indices - left_indices).astype(np.float32)
        denominators[denominators == 0] = 1.0
        weights = ((missing_indices - left_indices) / denominators).astype(np.float32)
        left_values = filled[:, left_indices]
        right_values = filled[:, right_indices]
        filled[:, missing_indices] = (
            left_values * (1.0 - weights) + right_values * weights
        )
    return filled


def normalize_signals(
    signals: np.ndarray, observed_mask: np.ndarray | None = None
) -> np.ndarray:
    """Per-window z-score normalization using observed samples only."""
    if signals.ndim == 1:
        signals = signals[None, :]
    normalized = np.empty_like(signals, dtype=np.float32)
    for row in range(signals.shape[0]):
        values = signals[row]
        if observed_mask is not None:
            values = values[~observed_mask]
        if values.size == 0:
            normalized[row] = 0.0
            continue
        mean = float(np.mean(values))
        std = float(np.std(values))
        if std < 1e-6:
            std = 1.0
        normalized[row] = (signals[row] - mean) / std
    return normalized


def _distribute_count(total: int, parts: int) -> list[int]:
    """Split an integer into a fixed number of nearly equal non-negative parts."""
    if parts <= 0:
        raise ValueError("parts must be positive")
    base, remainder = divmod(int(total), parts)
    return [base + (1 if index < remainder else 0) for index in range(parts)]


def build_multi_segment_mask(
    length: int,
    total_ratio: float,
    num_segments: int,
) -> np.ndarray:
    """Build evenly distributed non-overlapping missing segments with exact total size."""
    if not 0.0 <= total_ratio <= 1.0:
        raise ValueError(f"Missing ratio must be in [0, 1], got {total_ratio}")
    if num_segments < 1:
        raise ValueError("num_segments must be at least 1")
    mask = np.zeros(length, dtype=bool)
    if total_ratio == 0.0:
        return mask

    total_missing = max(1, min(length, round(length * total_ratio)))
    missing_lengths = _distribute_count(total_missing, num_segments)
    observed_lengths = _distribute_count(length - total_missing, num_segments + 1)

    cursor = 0
    for index, missing_length in enumerate(missing_lengths):
        cursor += observed_lengths[index]
        mask[cursor : cursor + missing_length] = True
        cursor += missing_length
    cursor += observed_lengths[-1]
    if cursor != length or int(mask.sum()) != total_missing:
        raise RuntimeError("Failed to construct evenly distributed missing mask")
    return mask


def inject_multi_missing(
    signals: np.ndarray,
    total_ratio: float,
    num_segments: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return NaN-filled signals and a mask for fragmented missing segments."""
    if signals.ndim == 1:
        signals = signals[None, :]
    mask = build_multi_segment_mask(signals.shape[1], total_ratio, num_segments)
    masked = signals.astype(np.float32, copy=True)
    masked[:, mask] = np.nan
    return masked, mask

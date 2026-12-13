from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from .missing import impute_missing, inject_missing, normalize_signals


def normalize_batch(signals: np.ndarray) -> np.ndarray:
    """Per-window z-score normalization for clean signals."""
    signals = np.asarray(signals, dtype=np.float32)
    means = signals.mean(axis=1, keepdims=True)
    stds = signals.std(axis=1, keepdims=True)
    stds[stds < 1e-6] = 1.0
    return ((signals - means) / stds).astype(np.float32)


def augment_batch(
    signals: np.ndarray,
    rng: np.random.Generator,
    config: dict[str, Any],
) -> np.ndarray:
    """Apply random contiguous missing-segment augmentation to a raw batch."""
    signals = np.asarray(signals, dtype=np.float32)
    output = normalize_batch(signals)
    if not config.get("enabled", False):
        return output

    probability = float(config.get("missing_probability", 0.75))
    ratios = [float(value) for value in config["ratios"]]
    positions = list(config["positions"])
    imputations = list(config["imputations"])
    groups: dict[tuple[float, str, str], list[int]] = defaultdict(list)

    for index in range(len(signals)):
        if rng.random() >= probability:
            continue
        ratio = float(rng.choice(ratios))
        position = str(rng.choice(positions))
        imputation = str(rng.choice(imputations))
        groups[(ratio, position, imputation)].append(index)

    for (ratio, position, imputation), indices in groups.items():
        subset = signals[indices]
        masked, mask = inject_missing(subset, ratio, position)
        filled = impute_missing(masked, mask, imputation)
        output[indices] = normalize_signals(filled, observed_mask=mask)
    return output.astype(np.float32, copy=False)

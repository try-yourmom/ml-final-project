import numpy as np

from ecg_missing.missing import build_multi_segment_mask


def test_multi_segment_mask_has_exact_total_and_count():
    mask = build_multi_segment_mask(720, 0.4, 4)
    assert mask.sum() == 288
    changes = np.diff(np.r_[False, mask, False].astype(int))
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    assert len(starts) == 4
    assert len(stops) == 4


def test_multi_segment_mask_is_evenly_distributed():
    mask = build_multi_segment_mask(720, 0.4, 8)
    changes = np.diff(np.r_[False, mask, False].astype(int))
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    centers = (starts + stops) / 2.0
    gaps = np.diff(centers)
    assert gaps.max() - gaps.min() <= 1.0

import numpy as np

from ecg_missing.bootstrap import metrics_from_confusion


def test_metrics_from_confusion():
    matrix = np.array([[8, 2], [1, 9]])
    accuracy, macro_f1 = metrics_from_confusion(matrix)
    assert abs(accuracy - 0.85) < 1e-8
    assert abs(macro_f1 - 0.8496240602) < 1e-6

import numpy as np
import torch
from torch import nn

from ecg_missing.evaluation import predict_probability_arrays


class DummyModel(nn.Module):
    def forward(self, x):
        batch = x.shape[0]
        return torch.tensor([[2.0, 1.0, 0.0, -1.0]], device=x.device).repeat(batch, 1)


def test_predict_probability_arrays_returns_normalized_probabilities():
    signals = np.random.default_rng(0).normal(size=(5, 720)).astype(np.float32)
    probabilities = predict_probability_arrays(
        DummyModel(), signals, torch.device("cpu"), batch_size=2
    )
    assert probabilities.shape == (5, 4)
    np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(5), atol=1e-6)

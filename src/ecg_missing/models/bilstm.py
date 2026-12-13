from __future__ import annotations

import torch
from torch import nn


class BiLSTMClassifier(nn.Module):
    """BiLSTM with a convolutional stem and attention pooling."""

    def __init__(
        self,
        num_classes: int = 2,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, 7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(
            input_size=32,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = nn.Linear(hidden_size * 2, 1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        x = self.stem(x).transpose(1, 2)
        x, _ = self.lstm(x)
        attention = torch.softmax(self.attention(x).squeeze(-1), dim=1)
        pooled = torch.sum(x * attention.unsqueeze(-1), dim=1)
        return self.classifier(pooled)

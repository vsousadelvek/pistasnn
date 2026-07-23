"""Baseline convolucional — mesma topologia da SNN, com ReLU."""

from __future__ import annotations

import torch
import torch.nn as nn

CHANNELS = (32, 64, 128, 256)


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNBaseline(nn.Module):
    """[Conv-BN-ReLU ×2 + MaxPool] ×4 → GAP → FC(1)."""

    def __init__(self, in_ch: int = 4):
        super().__init__()
        chans = (in_ch, *CHANNELS)
        self.features = nn.Sequential(*[ConvBlock(chans[i], chans[i + 1]) for i in range(4)])
        self.head = nn.Linear(CHANNELS[-1], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x).mean(dim=(2, 3))
        return self.head(f).squeeze(1)

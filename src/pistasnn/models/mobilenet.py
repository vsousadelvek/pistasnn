"""Baseline eficiente: MobileNetV3-Small adaptada a 4 bandas e 1 logito.

Competidora realista da SNN no cenário de borda (arquitetura projetada para
baixo custo em dispositivos móveis), treinada do zero no mesmo protocolo.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small


class MobileNetV3Small4ch(nn.Module):
    def __init__(self):
        super().__init__()
        m = mobilenet_v3_small(weights=None)
        conv0 = m.features[0][0]
        m.features[0][0] = nn.Conv2d(
            4, conv0.out_channels, kernel_size=conv0.kernel_size,
            stride=conv0.stride, padding=conv0.padding, bias=False,
        )
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, 1)
        self.net = m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)

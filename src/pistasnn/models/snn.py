"""SNN convolucional (snnTorch): LIF + gradiente substituto, codificação direta.

Topologia idêntica ao baseline ANN — [Conv-BN-LIF ×2 + MaxPool] ×4 → GAP → FC —
com o chip apresentado T vezes (codificação direta) e leitura pela média dos
logits acumulados. Quando record_stats=True, registra a taxa média de spikes
NA ENTRADA de cada camada (é ela que define os SynOps/energia da camada).
"""

from __future__ import annotations

import snntorch as snn
import torch
import torch.nn as nn
from snntorch import surrogate

from .ann import CHANNELS

N_LAYERS = 8  # 4 blocos × 2 convs


class SpikingCNN(nn.Module):
    def __init__(self, in_ch: int = 4, T: int = 4, beta: float = 0.95, learnable: bool = False):
        super().__init__()
        self.T = T
        chans = (in_ch, *CHANNELS)
        grad = surrogate.atan()

        def _lif() -> snn.Leaky:
            return snn.Leaky(
                beta=beta, spike_grad=grad, init_hidden=False,
                learn_beta=learnable, learn_threshold=learnable,
            )

        self.convs = nn.ModuleList()
        self.lifs = nn.ModuleList()
        self.pools = nn.ModuleList()
        for b in range(4):
            cin, cout = chans[b], chans[b + 1]
            self.convs.append(
                nn.ModuleList(
                    [
                        nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout)),
                        nn.Sequential(nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout)),
                    ]
                )
            )
            self.lifs.append(nn.ModuleList([_lif(), _lif()]))
            self.pools.append(nn.MaxPool2d(2))
        self.head = nn.Linear(CHANNELS[-1], 1)

        # taxas médias de spikes na entrada das camadas 1..7 (0 é entrada analógica)
        self.last_input_rates: list[float] | None = None

    def forward(self, x: torch.Tensor, record_stats: bool = False) -> torch.Tensor:
        mems: list[list[torch.Tensor | None]] = [[None, None] for _ in range(4)]
        in_sums = [0.0] * N_LAYERS
        in_counts = [0] * N_LAYERS
        logits = torch.zeros(x.shape[0], device=x.device)

        for _t in range(self.T):
            h = x
            for b in range(4):
                for c in range(2):
                    k = b * 2 + c
                    if record_stats and k > 0:
                        in_sums[k] += float(h.detach().sum())
                        in_counts[k] = h[0].numel()
                    cur = self.convs[b][c](h)
                    if mems[b][c] is None:
                        mems[b][c] = torch.zeros_like(cur)
                    spk, mems[b][c] = self.lifs[b][c](cur, mems[b][c])
                    h = spk
                h = self.pools[b](h)
            logits = logits + self.head(h.mean(dim=(2, 3))).squeeze(1)

        if record_stats:
            bs = x.shape[0]
            self.last_input_rates = [
                in_sums[k] / (in_counts[k] * bs * self.T) if in_counts[k] else 0.0
                for k in range(N_LAYERS)
            ]
        return logits / self.T

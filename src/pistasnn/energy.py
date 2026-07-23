"""Estimativa analítica de energia: MACs densos (ANN) vs SynOps esparsos (SNN).

Modelo padrão da literatura de SNNs: custo de operações em CMOS 45 nm de
Horowitz (ISSCC 2014) — 4,6 pJ por MAC (mult.+acum. FP32) e 0,9 pJ por
acumulação (AC). Na SNN, camadas alimentadas por spikes executam apenas
acumulações, proporcionais à taxa de disparo da entrada; a 1ª conv (entrada
analógica, codificação direta) e a FC final (entrada real do GAP) pagam MACs
em todos os T passos.
"""

from __future__ import annotations

from .models.ann import CHANNELS

E_MAC = 4.6e-12   # J (fp32)
E_AC = 0.9e-12    # J (fp32)
E_MAC8 = 0.23e-12  # J (int8: mult 0,2 + add 0,03 pJ, Horowitz 2014)
E_AC8 = 0.03e-12   # J (int8)

_CHIP = 128
_IN_CH = 4

# neurônios LIF (saídas das convs): custo de membrana = 1 MAC-eq./neurônio/passo
N_NEURONS = sum(
    c * (_CHIP // 2**b) ** 2
    for b, cs in enumerate([(32, 32), (64, 64), (128, 128), (256, 256)])
    for c in cs
)


def layer_specs() -> list[dict]:
    """MACs densos por conv, na ordem das 8 camadas (2 por bloco)."""
    specs = []
    chans = (_IN_CH, *CHANNELS)
    for b in range(4):
        size = _CHIP // (2**b)
        for c in range(2):
            cin = chans[b] if c == 0 else chans[b + 1]
            cout = chans[b + 1]
            specs.append(
                {
                    "layer": f"conv{b}.{c}",
                    "macs": 9 * cin * cout * size * size,
                }
            )
    specs.append({"layer": "fc", "macs": CHANNELS[-1]})
    return specs


def ann_energy() -> dict:
    specs = layer_specs()
    total_macs = sum(s["macs"] for s in specs)
    return {
        "model": "ann",
        "total_macs": total_macs,
        "energy_J": total_macs * E_MAC,
        "energy_int8_J": total_macs * E_MAC8,
        "layers": [{**s, "energy_J": s["macs"] * E_MAC} for s in specs],
    }


def snn_energy(input_rates: list[float], T: int) -> dict:
    """input_rates[k] = spikes médios por neurônio na ENTRADA da conv k (k≥1)."""
    specs = layer_specs()
    layers = []
    total = 0.0
    total_synops = 0.0
    mac_ops = 0.0
    for k, s in enumerate(specs):
        if s["layer"] == "fc" or k == 0:
            # entrada analógica: MAC denso em cada um dos T passos
            e = s["macs"] * T * E_MAC
            ops = s["macs"] * T
            kind = "MAC"
            mac_ops += ops
        else:
            ops = s["macs"] * input_rates[k] * T
            e = ops * E_AC
            kind = "AC"
            total_synops += ops
        total += e
        layers.append({**s, "kind": kind, "ops": ops, "energy_J": e})

    # atualização de membrana u = βu + I − ϑs: 1 MAC-eq. por neurônio por passo
    memb_ops = N_NEURONS * T
    mac_ops += memb_ops
    total += memb_ops * E_MAC
    layers.append({"layer": "membrana", "macs": memb_ops, "kind": "MAC",
                   "ops": memb_ops, "energy_J": memb_ops * E_MAC})

    return {
        "model": "snn",
        "T": T,
        "input_rates": input_rates,
        "total_synops": total_synops,
        "energy_J": total,
        "energy_int8_J": mac_ops * E_MAC8 + total_synops * E_AC8,
        "layers": layers,
    }

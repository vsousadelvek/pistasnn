"""Teste rápido: forward/backward dos dois modelos com dados sintéticos + energia."""

import torch

from pistasnn import energy
from pistasnn.models.ann import CNNBaseline
from pistasnn.models.snn import SpikingCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")
x = torch.rand(4, 4, 128, 128, device=device)
y = torch.tensor([0.0, 1.0, 0.0, 1.0], device=device)

for name, model in [("ann", CNNBaseline()), ("snn", SpikingCNN(T=4))]:
    model = model.to(device)
    crit = torch.nn.BCEWithLogitsLoss()
    logits = model(x, record_stats=True) if name == "snn" else model(x)
    loss = crit(logits, y)
    loss.backward()
    n = sum(p.numel() for p in model.parameters())
    print(f"{name}: logits={tuple(logits.shape)} loss={loss.item():.4f} params={n:,} OK")
    if name == "snn":
        print("  taxas de entrada (convs 1..7):", [round(r, 3) for r in model.last_input_rates])
        e = energy.snn_energy(model.last_input_rates, 4)
        print(f"  energia SNN (pesos aleatórios): {e['energy_J'] * 1e6:.2f} uJ")

ea = energy.ann_energy()
print(f"energia ANN densa: {ea['energy_J'] * 1e6:.2f} uJ ({ea['total_macs']:,} MACs)")

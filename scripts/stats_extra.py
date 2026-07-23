"""Resposta quantitativa ao parecer: bootstrap de ICs e contabilidade int8.

1. IC95 (bootstrap, B=2000) de ROC-AUC e F1 por modelo no teste + Δ AUC
   pareado (CNN − SNN) com IC95 (mesmos índices de reamostragem).
2. Energia sob aritmética int8 (Horowitz 45 nm: mult 0,2 pJ + add 0,03 pJ =>
   MAC 0,23 pJ; AC 0,03 pJ) para CNN e SNNs, incluindo o custo de atualização
   de membrana (1 MAC-equivalente por neurônio por passo), antes omitido.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from pistasnn import config
from pistasnn.energy import E_AC, E_MAC, layer_specs

B = 2000
E_MAC8 = 0.23e-12
E_AC8 = 0.03e-12

MODELOS = ["ann", "snn-t2", "snn-v2", "snn-t6", "snn-t8"]
NOMES = {"ann": "CNN", "snn-t2": "SNN T=2", "snn-v2": "SNN T=4", "snn-t6": "SNN T=6", "snn-t8": "SNN T=8"}

# neurônios LIF por camada (saídas das convs, pré-pooling)
_NEURONS = sum(
    c * (128 // 2**b) ** 2
    for b, cs in enumerate([(32, 32), (64, 64), (128, 128), (256, 256)])
    for c in cs
)


def boot():
    print(f"% ---- Bootstrap B={B} (teste) — AUC [IC95], F1 [IC95]")
    rng = np.random.default_rng(config.SEED)
    preds = {}
    for m in MODELOS:
        p = pd.read_parquet(config.RESULTS / m / "test_predictions.parquet").sort_values("id")
        thr = json.loads((config.RESULTS / m / "test_metrics.json").read_text())["threshold"]
        preds[m] = (p.prob.to_numpy(), p.label.to_numpy(), thr)

    n = len(preds["ann"][0])
    idx = rng.integers(0, n, size=(B, n))
    aucs, f1s = {}, {}
    for m in MODELOS:
        prob, y, thr = preds[m]
        a = np.empty(B)
        f = np.empty(B)
        for b in range(B):
            i = idx[b]
            a[b] = roc_auc_score(y[i], prob[i])
            f[b] = f1_score(y[i], prob[i] >= thr, zero_division=0)
        aucs[m], f1s[m] = a, f
        lo, hi = np.percentile(a, [2.5, 97.5])
        flo, fhi = np.percentile(f, [2.5, 97.5])
        print(f"{NOMES[m]:9s} AUC {roc_auc_score(y, prob):.4f} [{lo:.4f}, {hi:.4f}] | "
              f"F1 {f1_score(y, prob >= thr, zero_division=0):.4f} [{flo:.4f}, {fhi:.4f}]")

    print("% ---- Δ AUC pareado (CNN − modelo), IC95")
    for m in MODELOS[1:]:
        d = aucs["ann"] - aucs[m]
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"CNN − {NOMES[m]:9s}: {d.mean():.4f} [{lo:.4f}, {hi:.4f}]")
    print("% ---- Δ AUC pareado entre Ts consecutivos")
    for a, b in [("snn-t2", "snn-v2"), ("snn-v2", "snn-t6"), ("snn-t6", "snn-t8")]:
        d = aucs[b] - aucs[a]
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"{NOMES[b]} − {NOMES[a]}: {d.mean():.4f} [{lo:.4f}, {hi:.4f}]")


def int8():
    print("\n% ---- Energia por inferência: fp32 vs int8 (com custo de membrana)")
    specs = layer_specs()
    macs_first, macs_fc = specs[0]["macs"], specs[-1]["macs"]
    total_macs = sum(s["macs"] for s in specs)
    print(f"CNN     fp32 {total_macs * E_MAC * 1e6:7.0f} µJ | int8 {total_macs * E_MAC8 * 1e6:7.0f} µJ")
    for m in MODELOS[1:]:
        e = json.loads((config.RESULTS / m / "test_metrics.json").read_text())["energy"]
        T = e["T"]
        syn = e["total_synops"]
        membrana = _NEURONS * T  # 1 MAC-equivalente por neurônio por passo
        fp32 = (macs_first + macs_fc) * T * E_MAC + syn * E_AC + membrana * E_MAC
        i8 = (macs_first + macs_fc) * T * E_MAC8 + syn * E_AC8 + membrana * E_MAC8
        r32 = total_macs * E_MAC / fp32
        r8 = total_macs * E_MAC8 / i8
        print(f"{NOMES[m]:8s}fp32 {fp32 * 1e6:7.0f} µJ (CNN/x {r32:4.1f}) | "
              f"int8 {i8 * 1e6:7.0f} µJ (CNN/x {r8:4.1f}) | membrana T={T}: "
              f"{membrana * E_MAC * 1e6:.0f} µJ fp32")


if __name__ == "__main__":
    boot()
    int8()

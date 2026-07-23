"""Tabelas adicionais do artigo, impressas como linhas LaTeX prontas."""

from __future__ import annotations

import json

import pandas as pd

from pistasnn import config
from pistasnn.energy import layer_specs

CONFIGS = ["ann", "snn-t2", "snn-v2", "snn-t6", "snn-t8", "snn", "snn-bf16"]
NOMES = {
    "ann": "CNN", "snn-t2": "SNN $T{=}2$", "snn-v2": "SNN $T{=}4$ (v2)",
    "snn-t6": "SNN $T{=}6$", "snn-t8": "SNN $T{=}8$",
    "snn": "v1 (bf16, LIF fixo)", "snn-bf16": "bf16 $+$ PLIF",
}


def composicao():
    print("% ---- Tabela: composição do dataset (fonte × split)")
    s = pd.read_parquet(config.LABELS / "samples.parquet")
    s["tem_chip"] = s.id.map(lambda i: (config.CHIPS / f"{i}.npy").exists())
    s = s[s.tem_chip]
    ordem = ["mapbiomas", "nyt", "anac_publicos", "anac_privados", "vizinho", "aleatorio"]
    rotulos = {
        "mapbiomas": "MapBiomas (pistas)", "nyt": "NYT/Intercept (pistas)",
        "anac_publicos": "ANAC públicos (pistas)", "anac_privados": "ANAC privados (pistas)",
        "vizinho": "Negativos vizinhos", "aleatorio": "Negativos aleatórios",
    }
    tab = s.groupby(["kind", "split"]).size().unstack(fill_value=0)
    for k in ordem:
        if k not in tab.index:
            continue
        r = tab.loc[k]
        total = int(r.sum())
        print(f"{rotulos[k]} & {r.get('train', 0):,} & {r.get('val', 0):,} & {r.get('test', 0):,} & {total:,} \\\\"
              .replace(",", "."))
    t = tab.sum()
    print(f"\\midrule\nTotal & {int(t.get('train', 0)):,} & {int(t.get('val', 0)):,} & "
          f"{int(t.get('test', 0)):,} & {int(t.sum()):,} \\\\".replace(",", "."))


def recall_categorias():
    print("\n% ---- Tabela: recall por categoria × modelo (CNN, T=2, T=4)")
    s = pd.read_parquet(config.LABELS / "samples.parquet")
    cats = [
        ("MapBiomas não registrada", (s.kind == "mapbiomas") & (s.registered == False)),  # noqa: E712
        ("MapBiomas registrada", (s.kind == "mapbiomas") & (s.registered == True)),  # noqa: E712
        ("NYT/Intercept (2021)", s.kind == "nyt"),
        ("ANAC (cadastrada)", s.kind.str.startswith("anac").fillna(False)),
    ]
    modelos = ["ann", "snn-t2", "snn-v2"]
    preds = {}
    for m in modelos:
        thr = json.loads((config.RESULTS / m / "test_metrics.json").read_text())["threshold"]
        p = pd.read_parquet(config.RESULTS / m / "test_predictions.parquet")
        preds[m] = (p, thr)
    for nome, mask in cats:
        ids = set(s[s.label.eq(1) & mask].id)
        vals, n = [], 0
        for m in modelos:
            p, thr = preds[m]
            sub = p[p.id.isin(ids)]
            n = len(sub)
            vals.append(f"{(sub.prob >= thr).mean():.3f}".replace(".", ","))
        print(f"{nome} & {n} & " + " & ".join(vals) + " \\\\")


def arquitetura():
    print("\n% ---- Tabela: arquitetura (formas de saída p/ entrada 4×128×128)")
    specs = layer_specs()
    tam = 128
    chans = (4, 32, 32, 64, 64, 128, 128, 256, 256)
    for i, sp in enumerate(specs[:-1]):
        b, c = divmod(i, 2)
        size = tam // (2**b)
        cin, cout = chans[i], chans[i + 1]
        params = 9 * cin * cout + 2 * cout  # conv + BN(γ,β)
        pos = " $+$ MaxPool2" if c == 1 else ""
        print(f"conv{b}.{c} (3$\\times$3, {cin}$\\to${cout}){pos} & "
              f"{cout}$\\times${size}$\\times${size} & {params:,} & {sp['macs'] / 1e6:,.1f} \\\\"
              .replace(",", "."))
    print(f"GAP $+$ FC (256$\\to$1) & 1 & 257 & 0.0003 \\\\")


def custo_treino():
    print("\n% ---- Tabela: custo de treinamento por configuração")
    for d in CONFIGS:
        h = json.loads((config.RESULTS / d / "history.json").read_text())
        secs = pd.Series([r["secs"] for r in h])
        best = max(h, key=lambda r: r["val_auc"])
        total_h = secs.sum() / 3600
        print(f"{NOMES[d]} & {len(h)} & {secs.median():,.0f} & {total_h:,.1f} & {best['epoch']} \\\\"
              .replace(",", "."))


if __name__ == "__main__":
    composicao()
    recall_categorias()
    arquitetura()
    custo_treino()

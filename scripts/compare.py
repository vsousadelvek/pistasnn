"""Tabela comparativa SNN vs ANN + análise de clandestinidade por categoria.

Lê results/{snn,ann}/test_metrics.json e test_predictions.parquet e gera
results/summary.md com:
- métricas de detecção lado a lado + energia estimada por inferência;
- recall no teste por categoria de pista (MapBiomas registrada / não
  registrada / NYT-ilegal / ANAC), usando o limiar de cada modelo.
"""

from __future__ import annotations

import json

import pandas as pd

from pistasnn import config


def discover_models() -> list[str]:
    """Toda pasta em results/ com test_metrics.json é uma variante avaliada."""
    names = [d.name for d in config.RESULTS.iterdir() if (d / "test_metrics.json").exists()]
    return sorted(names, key=lambda n: (not n.startswith("ann"), n))


MODELS = discover_models()


def load(model: str):
    d = config.RESULTS / model
    metrics = json.loads((d / "test_metrics.json").read_text())
    preds = pd.read_parquet(d / "test_predictions.parquet")
    return metrics, preds


def main() -> None:
    samples = pd.read_parquet(config.LABELS / "samples.parquet")
    lines = ["# Resultados — SNN vs ANN\n"]

    rows = {}
    for m in MODELS:
        try:
            rows[m] = load(m)
        except FileNotFoundError:
            print(f"[aviso] resultados de '{m}' ainda não existem")
    if not rows:
        return

    # ---- tabela principal
    keys = [
        ("n_params", "Parâmetros"),
        ("roc_auc", "ROC-AUC"),
        ("pr_auc", "PR-AUC"),
        ("f1", "F1"),
        ("precision", "Precisão"),
        ("recall", "Recall"),
        ("balanced_acc", "Acurácia balanceada"),
        ("threshold", "Limiar (val)"),
    ]
    header = "| Métrica | " + " | ".join(m.upper() for m in rows) + " |"
    lines += [header, "|---" * (len(rows) + 1) + "|"]
    for key, label in keys:
        vals = []
        for m in rows:
            v = rows[m][0].get(key)
            vals.append(f"{v:,}" if isinstance(v, int) else f"{v:.4f}" if v is not None else "—")
        lines.append(f"| {label} | " + " | ".join(vals) + " |")

    evals = []
    for m in rows:
        e = rows[m][0]["energy"]
        detail = f"T={e['T']}" if "T" in e else f"{e['total_macs']:.2e} MACs"
        evals.append(f"{e['energy_J'] * 1e6:.1f} µJ ({detail})")
    lines.append("| Energia estimada/inferência | " + " | ".join(evals) + " |")
    if "ann" in rows:
        for m in rows:
            if m == "ann":
                continue
            ratio = rows["ann"][0]["energy"]["energy_J"] / rows[m][0]["energy"]["energy_J"]
            lines.append(f"\n**Razão de energia ANN/{m.upper()}: {ratio:.2f}×**")
        lines.append("")

    # ---- recall por categoria de pista
    lines.append("\n## Recall por categoria de pista (teste)\n")
    cats = {
        "MapBiomas não registrada": lambda s: (s.kind == "mapbiomas") & (s.registered == False),  # noqa: E712
        "MapBiomas registrada": lambda s: (s.kind == "mapbiomas") & (s.registered == True),  # noqa: E712
        "NYT/Intercept (ilegal)": lambda s: s.kind == "nyt",
        "ANAC (cadastrada)": lambda s: s.kind.str.startswith("anac"),
    }
    lines.append("| Categoria | N teste | " + " | ".join(f"Recall {m.upper()}" for m in rows) + " |")
    lines.append("|---|---|" + "---|" * len(rows))
    for cname, mask_fn in cats.items():
        cat_ids = set(samples[samples.label.eq(1) & mask_fn(samples)].id)
        vals, n_shown = [], 0
        for m in rows:
            metrics, preds = rows[m]
            sub = preds[preds.id.isin(cat_ids)]
            n_shown = len(sub)
            if len(sub) == 0:
                vals.append("—")
            else:
                rec = (sub.prob >= metrics["threshold"]).mean()
                vals.append(f"{rec:.3f}")
        lines.append(f"| {cname} | {n_shown} | " + " | ".join(vals) + " |")

    out = config.RESULTS / "summary.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nsalvo em {out}")


if __name__ == "__main__":
    main()

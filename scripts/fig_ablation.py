"""Figura central do artigo: fronteira acurácia × energia (teste).

Marcas: CNN = estrela preta (referência); curva SNN T=2/4/6/8 = círculos azuis
conectados; variantes de ablação (v1 e bf16+PLIF, ambas T=4) = losangos cinza
abertos. Cores Okabe-Ito (seguras para daltonismo) + redundância de forma;
rótulos diretos; grade recessiva. Saída PNG (300 dpi) e PDF vetorial.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pistasnn import config

AZUL = "#0072B2"   # Okabe-Ito blue
CINZA = "#7f7f7f"
FIGS = config.RESULTS / "figs"
FIGS.mkdir(parents=True, exist_ok=True)


def load(name: str) -> dict:
    m = json.loads((config.RESULTS / name / "test_metrics.json").read_text())
    return {"auc": m["roc_auc"], "f1": m["f1"], "uj": m["energy"]["energy_J"] * 1e6}


def main() -> None:
    cnn = load("ann")
    serie_t = {t: load(f"snn-{tag}") for t, tag in [(2, "t2"), (6, "t6"), (8, "t8")]}
    serie_t[4] = load("snn-v2")
    variantes = {"v1 (bf16, LIF fixo)": load("snn"), "bf16 + PLIF": load("snn-bf16")}

    fig, ax = plt.subplots(figsize=(5.6, 3.9), dpi=300)

    # pontos multi-semente exibem MÉDIA de 3 sementes ± 1 dp (N6 do revisor)
    import numpy as _np

    seeds = {
        2: ["snn-t2", "snn-t2-s43", "snn-t2-s44"],
        4: ["snn-v2", "snn-v2-s43", "snn-v2-s44"],
    }
    err = {}
    for t, dirs in seeds.items():
        vals = [load(d) for d in dirs]
        serie_t[t] = {
            "auc": float(_np.mean([v["auc"] for v in vals])),
            "uj": float(_np.mean([v["uj"] for v in vals])),
            "f1": serie_t[t]["f1"],
        }
        err[t] = float(_np.std([v["auc"] for v in vals], ddof=1))
    cnn_vals = [load(d)["auc"] for d in ("ann", "ann-s43", "ann-s44")]
    cnn = {**cnn, "auc": float(_np.mean(cnn_vals))}
    cnn_err = float(_np.std(cnn_vals, ddof=1))

    ts = sorted(serie_t)
    xs = [serie_t[t]["uj"] for t in ts]
    ys = [serie_t[t]["auc"] for t in ts]
    ax.plot(xs, ys, "-", color=AZUL, lw=1.6, zorder=3)
    ax.scatter(xs, ys, s=46, color=AZUL, zorder=4, label="SNN (fp32 + PLIF)")
    for t in err:
        ax.errorbar(serie_t[t]["uj"], serie_t[t]["auc"], yerr=err[t],
                    fmt="none", ecolor=AZUL, elinewidth=1.2, capsize=3, zorder=3)
    ax.errorbar(cnn["uj"], cnn["auc"], yerr=cnn_err,
                fmt="none", ecolor="black", elinewidth=1.2, capsize=3, zorder=3)
    desloc = {2: (2, 10), 4: (-2, 10), 6: (16, -20), 8: (0, 10)}
    for t in ts:
        ax.annotate(
            f"T={t}\n{serie_t[t]['uj']:.0f} µJ",
            (serie_t[t]["uj"], serie_t[t]["auc"]),
            textcoords="offset points", xytext=desloc[t],
            ha="center", fontsize=7, color="#333333",
        )

    ax.scatter([cnn["uj"]], [cnn["auc"]], marker="*", s=170, color="black", zorder=4, label="CNN (referência)")
    ax.annotate(
        f"CNN\n{cnn['uj']:.0f} µJ", (cnn["uj"], cnn["auc"]),
        textcoords="offset points", xytext=(0, -20), ha="center", fontsize=7, color="#333333",
    )

    for i, (nome, v) in enumerate(variantes.items()):
        ax.scatter([v["uj"]], [v["auc"]], marker="D", s=34, facecolors="none",
                   edgecolors=CINZA, linewidths=1.4, zorder=4,
                   label="ablações (T=4)" if i == 0 else None)
        ax.annotate(nome, (v["uj"], v["auc"]), textcoords="offset points",
                    xytext=(6, -3), ha="left", fontsize=6.5, color=CINZA)

    ax.set_xscale("log")
    ax.set_xlabel("Energia estimada por inferência (µJ, escala log)", fontsize=9)
    ax.set_ylabel("ROC-AUC (teste)", fontsize=9)
    ax.grid(True, which="both", alpha=0.22, lw=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.legend(loc="lower right", fontsize=7.5, frameon=False)

    fig.tight_layout()
    fig.savefig(FIGS / "fig_ablacao.png")
    fig.savefig(FIGS / "fig_ablacao.pdf")
    print(f"ok: {FIGS / 'fig_ablacao.pdf'}")

    print("\nTabela (teste):")
    print(f"{'modelo':22s} {'AUC':>7s} {'F1':>7s} {'µJ':>8s} {'CNN/x':>6s}")
    linhas = [("CNN", cnn)] + [(f"SNN T={t}", serie_t[t]) for t in ts] + list(variantes.items())
    for nome, v in linhas:
        print(f"{nome:22s} {v['auc']:7.4f} {v['f1']:7.4f} {v['uj']:8.0f} {cnn['uj'] / v['uj']:6.2f}")


if __name__ == "__main__":
    main()

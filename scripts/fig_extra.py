"""Figuras adicionais do artigo (todas a partir de dados já computados).

1. curvas_treino    — val AUC × época das 7 configurações
2. roc_pr           — ROC e PR sobrepostas (CNN, SNN T=2, T=4)
3. taxas_spike      — taxa de spikes na entrada de cada camada, por T
4. energia_camadas  — energia por camada: CNN vs SNN T=4
5. dist_probs       — distribuição da probabilidade por categoria de amostra
6. curva_triagem    — recall na célula × janelas sinalizadas (varredura do limiar)
7. mosaicos         — exemplos RGB: positivos por fonte, negativos, candidatas do mapa

Paleta Okabe-Ito (segura para daltonismo); rótulos diretos; grade recessiva.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pistasnn import config

FIGS = config.RESULTS / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

OI = {  # Okabe-Ito
    "azul": "#0072B2", "laranja": "#E69F00", "verde": "#009E73",
    "vermelho": "#D55E00", "roxo": "#CC79A7", "ceu": "#56B4E9",
    "amarelo": "#F0E442", "preto": "#000000", "cinza": "#7f7f7f",
}
CONFIGS = {
    "ann": ("CNN", OI["preto"], "--"),
    "snn-t2": ("SNN T=2", OI["ceu"], "-"),
    "snn-v2": ("SNN T=4", OI["azul"], "-"),
    "snn-t6": ("SNN T=6", OI["verde"], "-"),
    "snn-t8": ("SNN T=8", OI["vermelho"], "-"),
    "snn": ("v1 (bf16, LIF fixo)", OI["cinza"], ":"),
    "snn-bf16": ("bf16+PLIF", OI["laranja"], ":"),
}


def _ax(figsize=(5.6, 3.6)):
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    ax.grid(True, alpha=0.22, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)
    return fig, ax


def _save(fig, name: str):
    fig.tight_layout()
    fig.savefig(FIGS / f"{name}.png")
    fig.savefig(FIGS / f"{name}.pdf")
    plt.close(fig)
    print(f"ok: {name}")


def _serie(d: str) -> tuple[list, pd.Series]:
    h = json.loads((config.RESULTS / d / "history.json").read_text())
    xs = [r["epoch"] for r in h]
    ys = pd.Series([r["val_auc"] for r in h]).rolling(3, min_periods=1).mean()
    return xs, ys


def curvas_treino():
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), dpi=300, sharey=True)
    paineis = [
        ("(a) Receitas de treinamento (T=4)",
         [("ann", "CNN"), ("snn", "v1: bf16, LIF fixo"), ("snn-bf16", "bf16 + PLIF"), ("snn-v2", "fp32 + PLIF (v2)")]),
        ("(b) Passos de tempo (fp32 + PLIF)",
         [("snn-t2", "T=2"), ("snn-v2", "T=4"), ("snn-t6", "T=6"), ("snn-t8", "T=8")]),
    ]
    for ax, (titulo, series) in zip(axes, paineis):
        for d, nome in series:
            _, cor, ls = CONFIGS[d]
            xs, ys = _serie(d)
            ax.plot(xs, ys, ls, color=cor, lw=1.3, label=nome)
        ax.grid(True, alpha=0.22, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(titulo, fontsize=8.5)
        ax.set_xlabel("Época", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    axes[0].set_ylabel("ROC-AUC (validação, média móvel 3)", fontsize=9)
    axes[0].set_ylim(0.66, 0.97)
    _save(fig, "fig_curvas_treino")


def roc_pr():
    from sklearn.metrics import precision_recall_curve, roc_curve

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), dpi=300)
    sel = ["ann", "snn-v2", "snn-t2"]
    for d in sel:
        nome, cor, ls = CONFIGS[d]
        p = pd.read_parquet(config.RESULTS / d / "test_predictions.parquet")
        fpr, tpr, _ = roc_curve(p.label, p.prob)
        prec, rec, _ = precision_recall_curve(p.label, p.prob)
        axes[0].plot(fpr, tpr, ls, color=cor, lw=1.5, label=nome)
        axes[1].plot(rec, prec, ls, color=cor, lw=1.5, label=nome)
    axes[0].plot([0, 1], [0, 1], lw=0.6, color="#bbbbbb")
    for ax, (xl, yl) in zip(axes, [("Taxa de falsos positivos", "Taxa de verdadeiros positivos"),
                                   ("Recall", "Precisão")]):
        ax.grid(True, alpha=0.22, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel(xl, fontsize=9)
        ax.set_ylabel(yl, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7.5, frameon=False, loc="lower right" if xl.startswith("Taxa") else "lower left")
    _save(fig, "fig_roc_pr")


def taxas_spike():
    fig, ax = _ax((6.0, 3.4))
    largura = 0.2
    ts = [("snn-t2", 2), ("snn-v2", 4), ("snn-t6", 6), ("snn-t8", 8)]
    cores = [OI["ceu"], OI["azul"], OI["verde"], OI["vermelho"]]
    for i, ((d, T), cor) in enumerate(zip(ts, cores)):
        m = json.loads((config.RESULTS / d / "test_metrics.json").read_text())
        rates = m["energy"]["input_rates"][1:]  # camada 0 é entrada analógica
        xs = np.arange(len(rates)) + (i - 1.5) * largura
        ax.bar(xs, rates, width=largura, color=cor, label=f"T={T}")
    ax.set_xticks(range(7))
    ax.set_xticklabels([f"conv{b}.{c}" for b in range(4) for c in range(2)][1:], fontsize=8)
    ax.set_xlabel("Camada (entrada)", fontsize=9)
    ax.set_ylabel("Spikes por neurônio por passo", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False, ncols=4)
    _save(fig, "fig_taxas_spike")


def energia_camadas():
    fig, ax = _ax((6.0, 3.4))
    ann = json.loads((config.RESULTS / "ann" / "test_metrics.json").read_text())["energy"]["layers"]
    snn = json.loads((config.RESULTS / "snn-v2" / "test_metrics.json").read_text())["energy"]["layers"]
    nomes = [l["layer"] for l in ann]
    xs = np.arange(len(nomes))
    ax.bar(xs - 0.19, [l["energy_J"] * 1e6 for l in ann], width=0.36, color=OI["preto"], label="CNN (MAC denso)")
    ax.bar(xs + 0.19, [l["energy_J"] * 1e6 for l in snn], width=0.36, color=OI["azul"], label="SNN T=4 (AC esparso)")
    ax.set_xticks(xs)
    ax.set_xticklabels(nomes, fontsize=7.5, rotation=30)
    ax.set_ylabel("Energia (µJ)", fontsize=9)
    ax.set_yscale("log")
    ax.legend(fontsize=7.5, frameon=False)
    _save(fig, "fig_energia_camadas")


def dist_probs():
    samples = pd.read_parquet(config.LABELS / "samples.parquet")
    p = pd.read_parquet(config.RESULTS / "snn-v2" / "test_predictions.parquet").merge(samples, on="id")
    cats = [
        ("MapBiomas não reg.", (p.kind == "mapbiomas") & (p.registered == False)),  # noqa: E712
        ("MapBiomas reg.", (p.kind == "mapbiomas") & (p.registered == True)),  # noqa: E712
        ("NYT/Intercept", p.kind == "nyt"),
        ("ANAC", p.kind.str.startswith("anac")),
        ("neg. vizinho", p.kind == "vizinho"),
        ("neg. aleatório", p.kind == "aleatorio"),
    ]
    fig, ax = _ax((6.2, 3.4))
    dados = [p.loc[m, "prob"].to_numpy() for _, m in cats]
    bp = ax.boxplot(dados, vert=True, patch_artist=True, showfliers=False, widths=0.55)
    cores = [OI["vermelho"], OI["laranja"], OI["roxo"], OI["azul"], OI["cinza"], "#c8c8c8"]
    for patch, cor in zip(bp["boxes"], cores):
        patch.set_facecolor(cor)
        patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("black")
    thr = json.loads((config.RESULTS / "snn-v2" / "test_metrics.json").read_text())["threshold"]
    ax.axhline(thr, color=OI["preto"], lw=0.9, ls="--")
    ax.annotate(f"limiar={thr:.2f}", (5.6, thr), textcoords="offset points", xytext=(0, 4), fontsize=7)
    ax.set_xticklabels([c for c, _ in cats], fontsize=7.5, rotation=20)
    ax.set_ylabel("Probabilidade prevista (SNN T=4)", fontsize=9)
    _save(fig, "fig_dist_probs")


def curva_triagem():
    from pyproj import Transformer
    from scipy.spatial import cKDTree

    grade = pd.read_parquet(config.RESULTS / "map" / "grade_probs.parquet")
    mb = pd.read_parquet(config.LABELS / "mapbiomas.parquet")
    resumo = json.loads((config.RESULTS / "map" / "resumo.json").read_text())
    lon0, lat0 = resumo["celula"]["lon0"], resumo["celula"]["lat0"]
    known = mb[(~mb.registered) & mb.lon.between(lon0, lon0 + 0.5) & mb.lat.between(lat0, lat0 + 0.5)]

    tr = Transformer.from_crs("EPSG:4326", config.CRS_METRIC, always_xy=True)
    gx, gy = tr.transform(grade.lon.to_numpy(), grade.lat.to_numpy())
    kx, ky = tr.transform(known.lon.to_numpy(), known.lat.to_numpy())
    kdt = cKDTree(np.column_stack([gx, gy]))

    thrs = np.linspace(0.02, 0.95, 60)
    recalls, fracs = [], []
    for t in thrs:
        mask = grade.prob.to_numpy() >= t
        fracs.append(mask.mean() * 100)
        if mask.sum() == 0:
            recalls.append(0.0)
            continue
        pos_tree = cKDTree(np.column_stack([gx[mask], gy[mask]]))
        d, _ = pos_tree.query(np.column_stack([kx, ky]), k=1)
        recalls.append((d <= 2000).mean())

    fig, ax = _ax((5.6, 3.5))
    ax.plot(fracs, recalls, "-", color=OI["azul"], lw=1.6)
    thr_f1 = resumo["limiar"]
    i = int(np.argmin(np.abs(thrs - thr_f1)))
    ax.scatter([fracs[i]], [recalls[i]], s=45, color=OI["vermelho"], zorder=4)
    ax.annotate(f"limiar F1 ({thr_f1:.2f})\nrecall {recalls[i]:.2f}", (fracs[i], recalls[i]),
                textcoords="offset points", xytext=(10, -6), fontsize=7)
    ax.set_xlabel("Janelas sinalizadas (% da célula)", fontsize=9)
    ax.set_ylabel("Recall das pistas não reg. conhecidas", fontsize=9)
    ax.set_xscale("log")
    _save(fig, "fig_curva_triagem")


def _rgb(chip: np.ndarray) -> np.ndarray:
    x = np.clip((chip.astype(np.float32) - 1000.0) / 10_000.0, 0, 1)
    img = np.stack([x[2], x[1], x[0]], axis=-1)
    return np.clip(img / 0.30, 0, 1) ** 0.85


def _grade_mosaico(ids, dirpath, titulos, name, cols=6):
    rows = (len(ids) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.55, rows * 1.7), dpi=300)
    for ax, cid, tt in zip(np.ravel(axes), ids, titulos):
        ax.imshow(_rgb(np.load(dirpath / f"{cid}.npy")))
        ax.set_title(tt, fontsize=5.5)
    for ax in np.ravel(axes):
        ax.axis("off")
    _save(fig, name)


def mosaicos():
    samples = pd.read_parquet(config.LABELS / "samples.parquet")
    rng = np.random.default_rng(7)

    grupos = [
        ("mapbiomas", samples[(samples.kind == "mapbiomas") & (samples.registered == False)]),  # noqa: E712
        ("nyt", samples[samples.kind == "nyt"]),
        ("anac", samples[samples.kind.str.startswith("anac").fillna(False)]),
        ("vizinho", samples[samples.kind == "vizinho"]),
        ("aleatorio", samples[samples.kind == "aleatorio"]),
    ]
    ids, tts = [], []
    for nome, g in grupos:
        g = g[g.id.map(lambda s: (config.CHIPS / f"{s}.npy").exists())]
        pick = g.sample(min(6, len(g)), random_state=7)
        ids += pick.id.tolist()
        tts += [nome] * len(pick)
    _grade_mosaico(ids, config.CHIPS, tts, "fig_exemplos_chips", cols=6)

    # candidatas do mapa (janela mais provável de cada detecção 'nova_candidata')
    from pyproj import Transformer
    from scipy.spatial import cKDTree

    dets = json.loads((config.RESULTS / "map" / "detections.geojson").read_text())["features"]
    novas = [f for f in dets if f["properties"]["categoria"] == "nova_candidata"]
    novas = sorted(novas, key=lambda f: -f["properties"]["prob_max"])[:12]
    grade = pd.read_parquet(config.RESULTS / "map" / "grade_probs.parquet")
    tr = Transformer.from_crs("EPSG:4326", config.CRS_METRIC, always_xy=True)
    gx, gy = tr.transform(grade.lon.to_numpy(), grade.lat.to_numpy())
    kdt = cKDTree(np.column_stack([gx, gy]))
    ids, tts = [], []
    for f in novas:
        lon, lat = f["geometry"]["coordinates"]
        x, y = tr.transform(lon, lat)
        _, i = kdt.query([x, y], k=1)
        ids.append(grade.iloc[int(i)].id)
        tts.append(f"p={f['properties']['prob_max']:.2f}")
    _grade_mosaico(ids, config.DATA / "chips_map", tts, "fig_candidatas", cols=6)


if __name__ == "__main__":
    curvas_treino()
    roc_pr()
    taxas_spike()
    energia_camadas()
    dist_probs()
    curva_triagem()
    mosaicos()

"""Figuras de inspeção/artigo: mapa das amostras e mosaicos de chips RGB."""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pistasnn import config
from pistasnn.dataset import BOA_OFFSET, BOA_SCALE

FIG_DIR = config.RESULTS / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def rgb(chip: np.ndarray, gamma: float = 0.6) -> np.ndarray:
    """uint16 (4,H,W) -> RGB [0,1] com stretch para visualização."""
    x = np.clip((chip.astype(np.float32) - BOA_OFFSET) / BOA_SCALE, 0, 1)
    r, g, b = x[2], x[1], x[0]
    img = np.stack([r, g, b], axis=-1)
    p2, p98 = np.percentile(img, (2, 98))
    img = np.clip((img - p2) / max(p98 - p2, 1e-6), 0, 1)
    return img**gamma


def sample_map() -> None:
    df = pd.read_parquet(config.LABELS / "samples.parquet")
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    neg = df[df.label == 0]
    pos = df[df.label == 1]
    ax.scatter(neg.lon, neg.lat, s=1, c="#b0b0b0", label=f"negativos ({len(neg)})")
    ax.scatter(pos.lon, pos.lat, s=2, c="#c0392b", label=f"pistas ({len(pos)})")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="lower left", markerscale=6)
    ax.set_title("Amostras — Amazônia Legal")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "mapa_amostras.png")
    plt.close(fig)
    print(f"ok: {FIG_DIR / 'mapa_amostras.png'}")


def chip_grid(prefix: str, n: int = 24, name: str | None = None) -> None:
    df = pd.read_parquet(config.LABELS / "samples.parquet")
    ids = [i for i in df.id if i.startswith(prefix) and (config.CHIPS / f"{i}.npy").exists()][:n]
    if not ids:
        print(f"nenhum chip com prefixo '{prefix}'")
        return
    cols = 6
    rows = (len(ids) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2), dpi=130)
    for ax, cid in zip(np.ravel(axes), ids):
        ax.imshow(rgb(np.load(config.CHIPS / f"{cid}.npy")))
        ax.set_title(cid, fontsize=6)
    for ax in np.ravel(axes):
        ax.axis("off")
    out = FIG_DIR / f"chips_{name or prefix}.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print(f"ok: {out} ({len(ids)} chips)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="gera todas as figuras")
    args = ap.parse_args()
    sample_map()
    chip_grid("p", name="positivos")
    chip_grid("n", name="negativos")
    chip_grid("h", name="vizinhos")

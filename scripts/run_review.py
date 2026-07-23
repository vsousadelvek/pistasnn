"""Fila de computação da revisão (Revisor 2): baselines, sementes e células.

1. RF baseline (CPU)                       — piso clássico do problema  [M3]
2. MobileNetV3-Small (treino + eval)       — competidora eficiente      [M3]
3. Sementes extras 43/44 p/ CNN, T=2, T=4  — média±desvio               [M2]
4. Varredura de 3 células adicionais       — generalização da demo      [M4]

Log compartilhado em results/run_all.log (mesmo monitor)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import ROOT, log, run  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
from pistasnn import config  # noqa: E402
from pistasnn.data.sampling import _assign_split  # noqa: E402


def pick_extra_cells() -> dict[str, tuple[float, float]]:
    """3 células 0,5° de TESTE: floresta (0 pistas), agro (0 pistas), média (2-6)."""
    mb = pd.read_parquet(config.LABELS / "mapbiomas.parquet")
    unreg = mb[~mb.registered]
    w, s, e, n = config.AMAZONIA_BBOX
    lons = np.arange(np.ceil(w * 2) / 2, e - 0.5, 0.5)
    lats = np.arange(np.ceil(s * 2) / 2, n - 0.5, 0.5)
    cells = []
    for lo in lons:
        for la in lats:
            _, split = _assign_split(pd.Series([lo + 0.25]), pd.Series([la + 0.25]))
            if split.iloc[0] != "test":
                continue
            cnt = int(((unreg.lon >= lo) & (unreg.lon < lo + 0.5)
                       & (unreg.lat >= la) & (unreg.lat < la + 0.5)).sum())
            cells.append((lo, la, cnt))
    cells.sort()
    out = {}
    # faixas restritas a território brasileiro (o bbox vaza p/ países vizinhos)
    for lo, la, c in cells:
        if "floresta" not in out and c == 0 and -67 <= lo <= -60 and -5 <= la <= 0:
            out["floresta"] = (lo, la)
        if "agro" not in out and c == 0 and la <= -9 and -58 <= lo <= -50:
            out["agro"] = (lo, la)
        if "media" not in out and 2 <= c <= 6 and lo >= -70:
            out["media"] = (lo, la)
    return out


PY_ARGS_COMMON = ["--learnable", "--epochs", "60", "--patience", "15", "--resume", "--no-amp"]


def main() -> None:
    log("========== FILA DE REVISAO iniciada ==========")

    run("rf baseline", [str(ROOT / "scripts" / "rf_baseline.py")], retries=1)

    if run("treino MNV3", ["-m", "pistasnn.train", "--model", "mnv3", "--resume"], retries=1):
        run("eval MNV3", ["-m", "pistasnn.eval", "--model", "mnv3"], retries=1)

    for seed in (43, 44):
        if run(f"treino CNN s{seed}",
               ["-m", "pistasnn.train", "--model", "ann", "--tag", f"s{seed}", "--seed", str(seed), "--resume"],
               retries=1):
            run(f"eval CNN s{seed}", ["-m", "pistasnn.eval", "--model", "ann", "--tag", f"s{seed}"], retries=1)
    for seed in (43, 44):
        if run(f"treino T2 s{seed}",
               ["-m", "pistasnn.train", "--model", "snn", "--tag", f"t2-s{seed}", "--T", "2",
                "--seed", str(seed), *PY_ARGS_COMMON], retries=1):
            run(f"eval T2 s{seed}", ["-m", "pistasnn.eval", "--model", "snn", "--tag", f"t2-s{seed}"], retries=1)
    for seed in (43, 44):
        if run(f"treino V2 s{seed}",
               ["-m", "pistasnn.train", "--model", "snn", "--tag", f"v2-s{seed}", "--T", "4",
                "--seed", str(seed), *PY_ARGS_COMMON], retries=1):
            run(f"eval V2 s{seed}", ["-m", "pistasnn.eval", "--model", "snn", "--tag", f"v2-s{seed}"], retries=1)

    for nome, (lo, la) in pick_extra_cells().items():
        run(f"celula {nome}",
            ["-m", "pistasnn.inference", "--device", "cuda", "--name", nome, f"--cell={lo},{la}"],
            retries=2)

    log("FILA DE REVISAO COMPLETA")


if __name__ == "__main__":
    main()

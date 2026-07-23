"""Baseline clássico: Random Forest sobre estatísticas espectrais dos chips.

Estabelece o piso do problema com um método sem aprendizado de representação:
por banda (B,G,R,NIR) e por índices (NDVI, NDWI): média, desvio, p5/p50/p95;
+ fração de pixels 'claros' (solo exposto). Mesmo split espacial e limiar
escolhido na validação. Saída em results/rf/test_metrics.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from pistasnn import config
from pistasnn.dataset import BOA_OFFSET, BOA_SCALE


def feats(chip: np.ndarray) -> np.ndarray:
    x = np.clip((chip.astype(np.float32) - BOA_OFFSET) / BOA_SCALE, 0, 1)
    b, g, r, nir = x
    ndvi = (nir - r) / (nir + r + 1e-6)
    ndwi = (g - nir) / (g + nir + 1e-6)
    out = []
    for band in (b, g, r, nir, ndvi, ndwi):
        out += [band.mean(), band.std(), *np.percentile(band, (5, 50, 95))]
    bright = (r + g + b) / 3
    out.append(float((bright > 0.12).mean()))  # fração de solo exposto/claro
    return np.array(out, dtype=np.float32)


def load_split(df: pd.DataFrame, split: str):
    rows = df[df.split == split]
    X, y = [], []
    for r in rows.itertuples():
        p = config.CHIPS / f"{r.id}.npy"
        if p.exists():
            X.append(feats(np.load(p)))
            y.append(r.label)
    return np.stack(X), np.array(y)


def main() -> None:
    df = pd.read_parquet(config.LABELS / "samples.parquet")
    Xtr, ytr = load_split(df, "train")
    Xva, yva = load_split(df, "val")
    Xte, yte = load_split(df, "test")
    print(f"features: {Xtr.shape}")

    rf = RandomForestClassifier(
        n_estimators=500, min_samples_leaf=2, n_jobs=-1,
        class_weight="balanced", random_state=config.SEED,
    )
    rf.fit(Xtr, ytr)

    pva = rf.predict_proba(Xva)[:, 1]
    grid = np.linspace(0.02, 0.98, 193)
    thr = float(grid[int(np.argmax([f1_score(yva, pva >= t, zero_division=0) for t in grid]))])

    pte = rf.predict_proba(Xte)[:, 1]
    out = config.RESULTS / "rf"
    out.mkdir(parents=True, exist_ok=True)
    metrics = {
        "model": "rf",
        "n_test": int(len(yte)),
        "threshold": thr,
        "roc_auc": float(roc_auc_score(yte, pte)),
        "pr_auc": float(average_precision_score(yte, pte)),
        "f1": float(f1_score(yte, pte >= thr, zero_division=0)),
    }
    (out / "test_metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()

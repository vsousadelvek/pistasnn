"""Mapa de demonstração: varredura de uma célula 0,5°×0,5° do TESTE e
cruzamento das detecções com os cadastros públicos.

Passos:
1. escolhe a célula 0,5° com mais pistas NÃO registradas (MapBiomas) cujo
   bloco 1° pertence ao split de teste (região nunca vista no treino);
2. varre a célula em grade com passo de 640 m (janelas 1,28 km, 50% sobrep.);
3. roda o modelo (CPU por padrão — não disputa a GPU com a fila de ablação);
4. agrupa janelas positivas em detecções (DBSCAN, 900 m) e classifica cada
   uma por distância aos cadastros (2 km):
   - "registrada"                (ANAC ou MapBiomas registrada)
   - "conhecida_nao_registrada"  (MapBiomas não registrada / NYT)
   - "nova_candidata"            (longe de todos os cadastros)

Saídas em results/map/: detections.geojson, grade_probs.parquet, resumo.json,
mapa.png.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json

import numpy as np
import pandas as pd
import torch
from pyproj import Transformer
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

from . import config
from .data.s2chips import _fetch_chip
from .dataset import BOA_OFFSET, BOA_SCALE
from .train import build_model

MAP_DIR = config.RESULTS / "map"
MAP_CHIPS = config.DATA / "chips_map"
STEP_M = 640.0
REF_DIST_M = 2_000.0

_TO_M = Transformer.from_crs("EPSG:4326", config.CRS_METRIC, always_xy=True)


def _metric(lon, lat) -> np.ndarray:
    x, y = _TO_M.transform(np.asarray(lon), np.asarray(lat))
    return np.column_stack([x, y])


def _block_split(lon: float, lat: float) -> str:
    import hashlib

    b = f"{int(np.floor(lon / config.BLOCK_DEG))}_{int(np.floor(lat / config.BLOCK_DEG))}"
    h = int(hashlib.md5(f"{b}:{config.SEED}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    f = config.SPLIT_FRACTIONS
    return "train" if h < f["train"] else "val" if h < f["train"] + f["val"] else "test"


def pick_cell() -> tuple[float, float]:
    """(lon0, lat0) da célula 0,5° de teste com mais pistas não registradas."""
    mb = pd.read_parquet(config.LABELS / "mapbiomas.parquet")
    unreg = mb[~mb.registered].copy()
    unreg["cell"] = (np.floor(unreg.lon * 2) / 2).astype(str) + "|" + (np.floor(unreg.lat * 2) / 2).astype(str)
    counts = unreg.groupby("cell").size().sort_values(ascending=False)
    for cell, n in counts.items():
        lon0, lat0 = (float(v) for v in cell.split("|"))
        if _block_split(lon0 + 0.25, lat0 + 0.25) == "test":
            print(f"célula escolhida: ({lon0}, {lat0}) com {n} pistas não registradas conhecidas")
            return lon0, lat0
    raise RuntimeError("nenhuma célula de teste com pistas não registradas")


def build_grid(lon0: float, lat0: float) -> pd.DataFrame:
    lat_c = lat0 + 0.25
    dlat = STEP_M / 111_320.0
    dlon = STEP_M / (111_320.0 * max(np.cos(np.radians(lat_c)), 0.2))
    lons = np.arange(lon0, lon0 + 0.5, dlon)
    lats = np.arange(lat0, lat0 + 0.5, dlat)
    gl, gt = np.meshgrid(lons, lats)
    df = pd.DataFrame({"lon": gl.ravel(), "lat": gt.ravel()})
    df["id"] = [f"g{i:06d}" for i in range(len(df))]
    return df


def download_grid(grid: pd.DataFrame, workers: int) -> None:
    MAP_CHIPS.mkdir(parents=True, exist_ok=True)
    todo = grid.to_dict("records")
    stats: dict[str, int] = {}
    from tqdm import tqdm

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_fetch_chip, r, MAP_CHIPS) for r in todo]
        for f in tqdm(cf.as_completed(futs), total=len(futs), desc="janelas"):
            s = f.result()["status"]
            stats[s] = stats.get(s, 0) + 1
    print(f"download da grade: {stats}")


@torch.no_grad()
def predict_grid(grid: pd.DataFrame, device: str, batch: int = 16) -> pd.DataFrame:
    ckpt = torch.load(config.RESULTS / "snn-v2" / "best.pt", map_location=device, weights_only=False)
    targs = ckpt["args"]
    model = build_model("snn", targs.get("T", 4), targs.get("beta", 0.95), targs.get("learnable", False))
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()

    rows, buf_x, buf_i = [], [], []

    def flush() -> None:
        if not buf_x:
            return
        x = torch.from_numpy(np.stack(buf_x)).to(device)
        p = torch.sigmoid(model(x).float()).cpu().numpy()
        rows.extend({"id": i, "prob": float(pp)} for i, pp in zip(buf_i, p))
        buf_x.clear()
        buf_i.clear()

    from tqdm import tqdm

    for r in tqdm(grid.to_dict("records"), desc="inferência"):
        path = MAP_CHIPS / f"{r['id']}.npy"
        if not path.exists():
            continue
        x = np.load(path).astype(np.float32)
        x = np.clip((x - BOA_OFFSET) / BOA_SCALE, 0.0, 1.0)
        buf_x.append(x)
        buf_i.append(r["id"])
        if len(buf_x) >= batch:
            flush()
    flush()
    return grid.merge(pd.DataFrame(rows), on="id", how="inner")


def _load_refs() -> dict[str, np.ndarray]:
    refs = {}
    mb = pd.read_parquet(config.LABELS / "mapbiomas.parquet")
    refs["mb_reg"] = _metric(mb[mb.registered].lon, mb[mb.registered].lat)
    refs["mb_unreg"] = _metric(mb[~mb.registered].lon, mb[~mb.registered].lat)
    nyt = pd.read_parquet(config.LABELS / "nyt.parquet")
    refs["nyt"] = _metric(nyt.lon, nyt.lat)
    anac = pd.concat(
        [pd.read_parquet(config.LABELS / f"anac_{k}.parquet") for k in ("publicos", "privados")]
    )
    refs["anac"] = _metric(anac.lon, anac.lat)
    return refs


def detect_and_classify(probs: pd.DataFrame, thr: float) -> tuple[pd.DataFrame, dict]:
    pos = probs[probs.prob >= thr].copy()
    if len(pos) == 0:
        return pd.DataFrame(), {"detections": 0}

    xy = _metric(pos.lon, pos.lat)
    labels = DBSCAN(eps=900.0, min_samples=1).fit_predict(xy)
    pos["cluster"] = labels

    refs = _load_refs()
    trees = {k: cKDTree(v) for k, v in refs.items() if len(v)}

    dets = []
    for cid, g in pos.groupby("cluster"):
        cx, cy = _metric(g.lon, g.lat).mean(axis=0)
        best = g.loc[g.prob.idxmax()]
        dist = {k: float(t.query([cx, cy])[0]) for k, t in trees.items()}
        if min(dist.get("anac", 1e12), dist.get("mb_reg", 1e12)) <= REF_DIST_M:
            categoria = "registrada"
        elif min(dist.get("mb_unreg", 1e12), dist.get("nyt", 1e12)) <= REF_DIST_M:
            categoria = "conhecida_nao_registrada"
        else:
            categoria = "nova_candidata"
        dets.append(
            {
                "cluster": int(cid),
                "lat": float(best.lat),
                "lon": float(best.lon),
                "prob_max": float(g.prob.max()),
                "n_janelas": int(len(g)),
                "categoria": categoria,
                **{f"dist_{k}_m": round(v) for k, v in dist.items()},
            }
        )
    return pd.DataFrame(dets), {"detections": len(dets)}


def make_outputs(cell, grid_probs: pd.DataFrame, dets: pd.DataFrame, thr: float) -> None:
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    grid_probs.to_parquet(MAP_DIR / "grade_probs.parquet", index=False)

    feats = [
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [r.lon, r.lat]},
            "properties": {k: v for k, v in r._asdict().items() if k not in ("lon", "lat", "Index")},
        }
        for r in dets.itertuples()
    ]
    (MAP_DIR / "detections.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": feats}, ensure_ascii=False)
    )

    # recall das pistas não registradas conhecidas DENTRO da célula
    mb = pd.read_parquet(config.LABELS / "mapbiomas.parquet")
    lon0, lat0 = cell
    known = mb[
        (~mb.registered)
        & mb.lon.between(lon0, lon0 + 0.5)
        & mb.lat.between(lat0, lat0 + 0.5)
    ]
    found = 0
    if len(dets):
        det_tree = cKDTree(_metric(dets.lon, dets.lat))
        d, _ = det_tree.query(_metric(known.lon, known.lat), k=1)
        found = int((d <= REF_DIST_M).sum())

    resumo = {
        "celula": {"lon0": lon0, "lat0": lat0},
        "limiar": thr,
        "janelas_avaliadas": int(len(grid_probs)),
        "deteccoes": int(len(dets)),
        "por_categoria": dets.categoria.value_counts().to_dict() if len(dets) else {},
        "pistas_nao_reg_conhecidas_na_celula": int(len(known)),
        "encontradas": found,
        "recall_celula": round(found / max(len(known), 1), 3),
    }
    (MAP_DIR / "resumo.json").write_text(json.dumps(resumo, indent=1, ensure_ascii=False))
    print(json.dumps(resumo, indent=1, ensure_ascii=False))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    sc = ax.scatter(grid_probs.lon, grid_probs.lat, c=grid_probs.prob, s=4, cmap="viridis", vmin=0, vmax=1)
    plt.colorbar(sc, ax=ax, label="probabilidade de pista")
    cores = {"registrada": "#3498db", "conhecida_nao_registrada": "#e67e22", "nova_candidata": "#e74c3c"}
    for cat, cor in cores.items():
        sub = dets[dets.categoria == cat] if len(dets) else pd.DataFrame()
        if len(sub):
            ax.scatter(sub.lon, sub.lat, facecolors="none", edgecolors=cor, s=120, linewidths=1.8, label=f"{cat} ({len(sub)})")
    known_plot = pd.read_parquet(config.LABELS / "mapbiomas.parquet")
    known_plot = known_plot[
        (~known_plot.registered)
        & known_plot.lon.between(lon0, lon0 + 0.5)
        & known_plot.lat.between(lat0, lat0 + 0.5)
    ]
    ax.scatter(known_plot.lon, known_plot.lat, marker="x", c="white", s=40, label=f"MapBiomas não reg. ({len(known_plot)})")
    ax.set_title(f"Varredura SNN-v2 — célula ({lon0}, {lat0})")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(MAP_DIR / "mapa.png")


def main() -> None:
    global MAP_DIR, MAP_CHIPS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cpu", help="cpu (padrão, não disputa GPU) ou cuda")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--threshold", type=float, default=None, help="padrão: limiar do snn-v2 no val")
    ap.add_argument("--cell", default=None, help="'lon0,lat0' do canto SW; padrão: célula auto")
    ap.add_argument("--name", default="", help="sufixo dos diretórios de saída (map-<name>)")
    args = ap.parse_args()

    if args.name:
        MAP_DIR = config.RESULTS / f"map-{args.name}"
        MAP_CHIPS = config.DATA / f"chips_map_{args.name}"

    thr = args.threshold
    if thr is None:
        thr = json.loads((config.RESULTS / "snn-v2" / "test_metrics.json").read_text())["threshold"]

    cell = tuple(float(v) for v in args.cell.split(",")) if args.cell else pick_cell()
    grid = build_grid(*cell)
    print(f"grade: {len(grid)} janelas")
    download_grid(grid, args.workers)
    probs = predict_grid(grid, args.device)
    dets, _ = detect_and_classify(probs, thr)
    make_outputs(cell, probs, dets, thr)


if __name__ == "__main__":
    main()

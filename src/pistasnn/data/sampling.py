"""Amostragem: positivos (pistas) + negativos (vizinho/aleatório) -> samples.parquet.

- Positivos: ANAC (públicos+privados), NYT/Intercept e MapBiomas, dedup
  radial de DEDUP_DIST_M entre fontes (prioridade anac > nyt > mapbiomas);
- Negativos "vizinho" (kind=vizinho, id h*): anel de 3–8 km de uma pista;
- Negativos "aleatorio" (kind=aleatorio, id n*): uniforme na área de estudo;
- Todo negativo fica a >= MIN_DIST_NEG_M de qualquer pista;
- Split espacial determinístico por bloco de BLOCK_DEG graus (md5 do bloco
  + SEED) — MESMA regra de src/pistasnn/inference.py::_block_split.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree

from .. import config

# prioridade de dedup: menor vence (fonte mais autoritativa)
SOURCE_PRIORITY = {
    "anac_publicos": 0,
    "anac_privados": 1,
    "nyt": 2,
    "mapbiomas": 3,
}

_TO_M = Transformer.from_crs("EPSG:4326", config.CRS_METRIC, always_xy=True)
_TO_GEO = Transformer.from_crs(config.CRS_METRIC, "EPSG:4326", always_xy=True)

VIZINHO_INNER_M = 3_000.0
VIZINHO_OUTER_M = 8_000.0


# ---------------------------------------------------------------- split


def _block_keys(lons: pd.Series, lats: pd.Series) -> pd.Series:
    bx = np.floor(np.asarray(lons, dtype=float) / config.BLOCK_DEG).astype(int)
    by = np.floor(np.asarray(lats, dtype=float) / config.BLOCK_DEG).astype(int)
    return pd.Series([f"{x}_{y}" for x, y in zip(bx, by)], index=lons.index)


def _split_for_block(block: str) -> str:
    h = int(hashlib.md5(f"{block}:{config.SEED}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    f = config.SPLIT_FRACTIONS
    return "train" if h < f["train"] else "val" if h < f["train"] + f["val"] else "test"


def _assign_split(lons: pd.Series, lats: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(blocos 1°×1°, split) por ponto — determinístico, idêntico a inference._block_split."""
    blocks = _block_keys(lons, lats)
    mapping = {b: _split_for_block(b) for b in blocks.unique()}
    return blocks, blocks.map(mapping)


# ------------------------------------------------------------ área de estudo


def _study_geometry():
    """Polígono da Amazônia Legal se existir; senão o bbox (fallback do config)."""
    if config.AMAZONIA_POLY.exists():
        import geopandas as gpd

        gdf = gpd.read_file(config.AMAZONIA_POLY)
        return gdf.to_crs("EPSG:4326").union_all()
    w, s, e, n = config.AMAZONIA_BBOX
    return shapely.box(w, s, e, n)


def _inside_area(lons: np.ndarray, lats: np.ndarray, geom) -> np.ndarray:
    return np.asarray(shapely.contains_xy(geom, lons, lats))


# ---------------------------------------------------------------- positivos


def _load_source(name: str, path: Path) -> pd.DataFrame | None:
    if not path.exists():
        print(f"[aviso] {path.name} ausente — fonte '{name}' ignorada")
        return None
    df = pd.read_parquet(path)
    df = df.rename(columns={c: str(c).strip().lower() for c in df.columns})
    lon_col = next((c for c in df.columns if "lon" in c or "long" in c), None)
    lat_col = next((c for c in df.columns if c == "lat" or c.startswith("lat")), None)
    if lon_col is None or lat_col is None:
        raise RuntimeError(f"{path} sem colunas lon/lat: {list(df.columns)}")
    out = pd.DataFrame({"lon": df[lon_col], "lat": df[lat_col]})
    nome_col = next((c for c in df.columns if c in ("nome", "name")), None)
    out["nome"] = df[nome_col].fillna("").astype(str) if nome_col else ""
    if "registered" in df.columns:
        out["registered"] = df["registered"].astype(bool)
    else:
        out["registered"] = name in ("anac_publicos", "anac_privados")
    out["kind"] = name
    return out[["lon", "lat", "nome", "registered", "kind"]]


def load_positives() -> pd.DataFrame:
    frames = []
    for name, fname in [
        ("anac_publicos", "anac_publicos.parquet"),
        ("anac_privados", "anac_privados.parquet"),
        ("nyt", "nyt.parquet"),
        ("mapbiomas", "mapbiomas.parquet"),
    ]:
        df = _load_source(name, config.LABELS / fname)
        if df is not None and len(df):
            frames.append(df)
    if not frames:
        raise RuntimeError("nenhuma fonte de rótulos encontrada — rode download_labels antes")
    pos = pd.concat(frames, ignore_index=True)

    geom = _study_geometry()
    keep = _inside_area(pos.lon.to_numpy(), pos.lat.to_numpy(), geom)
    pos = pos[keep].reset_index(drop=True)
    print(f"positivos na área de estudo: {len(pos)}")

    # dedup radial entre fontes: prioridade menor vence; registered desempata
    pos["_prio"] = pos.kind.map(SOURCE_PRIORITY)
    pos["_reg"] = (~pos.registered).astype(int)
    pos = pos.sort_values(["_prio", "_reg", "lat", "lon"], kind="mergesort").reset_index(drop=True)

    xy = np.column_stack(_TO_M.transform(pos.lon, pos.lat))
    tree = cKDTree(xy)
    pairs = tree.query_pairs(config.DEDUP_DIST_M, output_type="ndarray")
    # adjacência: para cada ponto, vizinhos de MENOR índice (prioridade maior)
    blocked = np.zeros(len(pos), dtype=bool)
    if len(pairs):
        adj: dict[int, set[int]] = {}
        for a, b in pairs:
            adj.setdefault(int(a), set()).add(int(b))
            adj.setdefault(int(b), set()).add(int(a))
        kept: set[int] = set()
        for i in range(len(pos)):
            if any(j in kept for j in adj.get(i, ())):
                blocked[i] = True
            else:
                kept.add(i)
    pos = pos[~blocked].reset_index(drop=True)
    print(f"após dedup ({config.DEDUP_DIST_M:.0f} m): {len(pos)} positivos")

    pos["id"] = [f"p{i:06d}" for i in range(1, len(pos) + 1)]
    pos["label"] = 1
    return pos[["id", "lon", "lat", "nome", "registered", "kind", "label"]]


# ---------------------------------------------------------------- negativos


def _sample_vizinhos(pos: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Um vizinho por positivo: anel de 3–8 km, >= MIN_DIST de qualquer pista."""
    pos_xy = np.column_stack(_TO_M.transform(pos.lon, pos.lat))
    tree = cKDTree(pos_xy)
    geom = _study_geometry()
    out = []
    misses = 0
    for i, row in enumerate(pos.itertuples()):
        ax, ay = pos_xy[i]
        got = None
        for _ in range(300):
            ang = rng.uniform(0, 2 * np.pi)
            d = rng.uniform(VIZINHO_INNER_M, VIZINHO_OUTER_M)
            cx, cy = ax + d * np.cos(ang), ay + d * np.sin(ang)
            clon, clat = _TO_GEO.transform(cx, cy)
            if not _inside_area(np.array([clon]), np.array([clat]), geom)[0]:
                continue
            if tree.query([cx, cy], k=1)[0] < config.MIN_DIST_NEG_M:
                continue
            got = (clon, clat)
            break
        if got is None:
            misses += 1
            continue
        out.append({"lon": got[0], "lat": got[1]})
    if misses:
        print(f"[aviso] {misses} âncoras sem vizinho válido (área/borda)")
    df = pd.DataFrame(out)
    df["kind"] = "vizinho"
    df["registered"] = False
    df["nome"] = ""
    df["label"] = 0
    df["id"] = [f"h{i:06d}" for i in range(1, len(df) + 1)]
    return df[["id", "lon", "lat", "nome", "registered", "kind", "label"]]


def _sample_aleatorios(pos: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """NEG_POS_RATIO aleatórios por positivo, >= MIN_DIST de qualquer pista."""
    target = len(pos) * config.NEG_POS_RATIO
    pos_xy = np.column_stack(_TO_M.transform(pos.lon, pos.lat))
    tree = cKDTree(pos_xy)
    geom = _study_geometry()
    w, s, e, n = config.AMAZONIA_BBOX

    lons = rng.uniform(w, e, size=target * 4)
    lats = rng.uniform(s, n, size=target * 4)
    inside = _inside_area(lons, lats, geom)
    cand_lon, cand_lat = lons[inside], lats[inside]
    xy = np.column_stack(_TO_M.transform(cand_lon, cand_lat))
    dists = tree.query(xy, k=1)[0]
    ok = dists >= config.MIN_DIST_NEG_M
    take = min(int(ok.sum()), target)
    sel = np.flatnonzero(ok)[:take]
    if take < target:
        print(f"[aviso] aleatórios: {take}/{target} válidos na 1ª rodada "
              f"(densidade de pistas); completando com nova rodada")
        # segunda rodada com mais candidatos
        extra = target - take
        lons2 = rng.uniform(w, e, size=extra * 8)
        lats2 = rng.uniform(s, n, size=extra * 8)
        inside2 = _inside_area(lons2, lats2, geom)
        cl, ct = lons2[inside2], lats2[inside2]
        xy2 = np.column_stack(_TO_M.transform(cl, ct))
        ok2 = tree.query(xy2, k=1)[0] >= config.MIN_DIST_NEG_M
        cl, ct = cl[ok2], ct[ok2]
        cand_lon = np.concatenate([cand_lon[sel], cl[:extra]])
        cand_lat = np.concatenate([cand_lat[sel], ct[:extra]])
    else:
        cand_lon, cand_lat = cand_lon[sel], cand_lat[sel]

    df = pd.DataFrame({"lon": cand_lon, "lat": cand_lat})
    df["kind"] = "aleatorio"
    df["registered"] = False
    df["nome"] = ""
    df["label"] = 0
    df["id"] = [f"n{i:06d}" for i in range(1, len(df) + 1)]
    return df[["id", "lon", "lat", "nome", "registered", "kind", "label"]]


# ------------------------------------------------------------------ main


def build_samples() -> pd.DataFrame:
    rng = np.random.default_rng(config.SEED)
    pos = load_positives()
    viz = _sample_vizinhos(pos, rng)
    ale = _sample_aleatorios(pos, rng)

    df = pd.concat([pos, viz, ale], ignore_index=True)
    _, splits = _assign_split(df.lon, df.lat)
    df["split"] = splits.to_numpy()
    df = df.sort_values("id", kind="mergesort").reset_index(drop=True)

    out = config.LABELS / "samples.parquet"
    df.to_parquet(out, index=False)
    print(f"\namostras: {len(df)} -> {out}")
    print(df.groupby(["kind", "split"]).size().unstack(fill_value=0).to_string())
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="recria samples.parquet mesmo se existir")
    args = ap.parse_args()
    out = config.LABELS / "samples.parquet"
    if out.exists() and not args.force:
        print(f"{out} já existe — use --force para refazer")
        return
    build_samples()


if __name__ == "__main__":
    main()

"""Download dos chips Sentinel-2 -> data/chips/{id}.npy (4×128×128 uint16).

Para cada amostra de data/labels/samples.parquet:
1. busca cenas sentinel-2-l2a no STAC (Element84 Earth Search) numa caixa de
   ~±0,02° em torno do ponto, na janela DATE_RANGE e com eo:cloud_cover
   <= MAX_SCENE_CLOUD;
2. para as cenas em ordem de menor nuvem, calcula a janela de CHIP_SIZE
   pixels de 10 m centrada no ponto e exige fração de pixels inválidos
   (SCL em SCL_INVALID) <= MAX_CHIP_INVALID no chip;
3. grava as 4 bandas 10 m (B02,B03,B04,B08 -> blue,green,red,nir) empilhadas
   como uint16 — reflectância L2A bruta; o offset/escalonamento
   (DN-1000)/10⁴ é aplicado em dataset.py/figures.py.

Resumível: chips existentes são pulados. `python -m pistasnn.data.s2chips`.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.windows import Window
from tqdm import tqdm

from .. import config

MAX_ITEMS_SEARCH = 50
MAX_ITEMS_TRY = 8
_SEARCH_PAD_DEG = 0.02

_CLIENT = None


def _client():
    global _CLIENT
    if _CLIENT is None:
        from pystac_client import Client

        _CLIENT = Client.open(config.STAC_URL)
    return _CLIENT


def _utm_epsg(lon: float, lat: float) -> int:
    zone = int(np.floor((lon + 180) / 6)) + 1
    return (32700 if lat < 0 else 32600) + zone


def _asset_href(item, key: str) -> str:
    href = item.assets[key].href
    if href.startswith("http"):
        return href
    base = item.get_self_href() or config.STAC_URL
    return urljoin(base, href)


def _search_items(lon: float, lat: float) -> list:
    search = _client().search(
        collections=[config.S2_COLLECTION],
        bbox=[lon - _SEARCH_PAD_DEG, lat - _SEARCH_PAD_DEG,
              lon + _SEARCH_PAD_DEG, lat + _SEARCH_PAD_DEG],
        datetime=config.DATE_RANGE,
        query={"eo:cloud_cover": {"lt": config.MAX_SCENE_CLOUD}},
        max_items=MAX_ITEMS_SEARCH,
    )
    items = list(search.items())
    items.sort(key=lambda it: it.properties.get("eo:cloud_cover", 100.0))
    return items


def _chip_window(src, x: float, y: float) -> tuple[int, int] | None:
    """(col_off, row_off) da janela CHIP_SIZE×CHIP_SIZE centrada em (x,y) no CRS do raster."""
    try:
        row, col = src.rowcol(x, y)
    except Exception:
        return None
    c0, r0 = col - config.CHIP_SIZE // 2, row - config.CHIP_SIZE // 2
    if c0 < 0 or r0 < 0 or c0 + config.CHIP_SIZE > src.width or r0 + config.CHIP_SIZE > src.height:
        return None
    return c0, r0


def _scl_invalid_frac(item, x: float, y: float) -> float | None:
    """Fração de pixels SCL inválidos na janela equivalente (20 m -> CHIP_SIZE/2 px)."""
    n = config.CHIP_SIZE // 2
    with rasterio.open(_asset_href(item, "scl")) as src:
        try:
            row, col = src.rowcol(x, y)
        except Exception:
            return None
        c0, r0 = col - n // 2, row - n // 2
        if c0 < 0 or r0 < 0 or c0 + n > src.width or r0 + n > src.height:
            return None
        arr = src.read(1, window=Window(c0, r0, n, n))
    return float(np.isin(arr, config.SCL_INVALID).mean())


def _try_item(item, lon: float, lat: float):
    """Retorna o array (4,128,128) uint16 ou um status ('nuvem'/'borda'/...)."""
    needed = ("blue", "green", "red", "nir", "scl")
    if not all(k in item.assets for k in needed):
        return "sem_cena"

    epsg = item.properties.get("proj:epsg") or _utm_epsg(lon, lat)
    xy = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform(lon, lat)
    x, y = float(xy[0]), float(xy[1])

    with rasterio.open(_asset_href(item, "blue")) as src:
        # o CRS do asset pode diferir do proj:epsg do item — usa o do raster
        if src.crs is not None and src.crs.to_epsg() != epsg:
            x, y = Transformer.from_crs(f"EPSG:{epsg}", src.crs, always_xy=True).transform(x, y)
        win = _chip_window(src, x, y)
        if win is None:
            return "borda"
        window = Window(win[0], win[1], config.CHIP_SIZE, config.CHIP_SIZE)

    frac = _scl_invalid_frac(item, x, y)
    if frac is None:
        return "borda"
    if frac > config.MAX_CHIP_INVALID:
        return "nuvem"

    bands = []
    for key in config.BANDS:
        with rasterio.open(_asset_href(item, key)) as src:
            bands.append(src.read(1, window=window).astype(np.uint16))
    return np.stack(bands)


def _fetch_chip(row: dict, out_dir) -> dict:
    """Baixa o chip de uma amostra/janela. Retorna {'id', 'status', ...}."""
    sid = str(row["id"])
    lon, lat = float(row["lon"]), float(row["lat"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{sid}.npy"
    if dest.exists():
        return {"id": sid, "status": "existe"}

    try:
        items = _search_items(lon, lat)
        if not items:
            return {"id": sid, "status": "sem_cena"}
        saw_nuvem = saw_borda = False
        for item in items[:MAX_ITEMS_TRY]:
            res = _try_item(item, lon, lat)
            if isinstance(res, np.ndarray):
                np.save(dest, res)
                return {"id": sid, "status": "ok", "scene": item.id}
            saw_nuvem |= res == "nuvem"
            saw_borda |= res == "borda"
        status = "nuvem" if saw_nuvem else ("borda" if saw_borda else "sem_cena")
        return {"id": sid, "status": status}
    except Exception as err:  # noqa: BLE001 — uma amostra ruim não derruba o lote
        return {"id": sid, "status": "erro", "erro": str(err)[:200]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--split", default="all", choices=["all", "train", "val", "test"])
    ap.add_argument("--limit", type=int, default=0, help="processa no máximo N amostras")
    args = ap.parse_args()

    samples = pd.read_parquet(config.LABELS / "samples.parquet")
    if args.split != "all":
        samples = samples[samples.split == args.split]
    samples = samples.reset_index(drop=True)
    if args.limit:
        samples = samples.head(args.limit)

    out_dir = config.CHIPS
    todo = [r for r in samples.to_dict("records") if not (out_dir / f"{r['id']}.npy").exists()]
    print(f"{len(samples)} amostras | {len(todo)} chips a baixar | workers={args.workers}")
    if not todo:
        return

    stats: dict[str, int] = {}
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_fetch_chip, r, out_dir) for r in todo]
        for f in tqdm(cf.as_completed(futs), total=len(futs), desc="chips"):
            s = f.result()["status"]
            stats[s] = stats.get(s, 0) + 1
    print(f"download de chips: {stats}")
    if stats.get("erro"):
        print("[aviso] há erros — rode de novo (retomável) ou inspecione a rede")


if __name__ == "__main__":
    main()

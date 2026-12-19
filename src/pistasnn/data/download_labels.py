"""Download dos rótulos públicos -> data/labels/*.parquet.

Fontes (ver README, seção "Dados e fontes"):
- ANAC dados abertos: AerodromosPublicos.csv / AerodromosPrivados.csv
  (aeródromos de uso público e privativo — referência de "pista registrada");
- NYT/Intercept via Earthrise Media: Illegal-Airstrips-NYT-Intercept-Public
  (.geojson/.csv — 1.269 pistas clandestinas verificadas);
- MapBiomas — Pistas de Pouso: dois shapefiles (registradas / não registradas)
  baixados manualmente da plataforma (--mapbiomas-dir), pois a plataforma
  não expõe URL direta estável.

Saídas em data/labels/:
  anac_publicos.parquet, anac_privados.parquet  (lon, lat, nome)
  nyt.parquet                                   (lon, lat, nome)
  mapbiomas.parquet                             (lon, lat, registered, nome)
  osm_airstrips.parquet                         (opcional, --osm)
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path
from urllib.parse import quote

import geopandas as gpd
import pandas as pd
import requests

from .. import config

ANAC_BASE = "https://sistemas.anac.gov.br/dadosabertos/Aerodromos"
ANAC_FILES = {
    "anac_publicos": (
        f"{ANAC_BASE}/Aeródromos Públicos/Lista de aeródromos públicos/"
        "Aerodromos Públicos/AerodromosPublicos.csv"
    ),
    "anac_privados": (
        f"{ANAC_BASE}/Aeródromos Privados/Lista de aeródromos privados/"
        "Aerodromos Privados/AerodromosPrivados.csv"
    ),
}
NYT_BASE = (
    "https://raw.githubusercontent.com/earthrise-media/mining-detector"
    "/main/data/airstrips"
)
NYT_FILES = {
    "nyt_geojson": f"{NYT_BASE}/Illegal-Airstrips-NYT-Intercept-Public.geojson",
    "nyt_csv": f"{NYT_BASE}/Illegal-Airstrips-NYT-Intercept-Public.csv",
}

_UA = {"User-Agent": "pistasnn/0.1 (pesquisa; dados públicos)"}


def _download(url: str, dest: Path, tries: int = 3) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    safe = quote(url, safe=":/?#[]@!$&'()*+,;=%")
    for attempt in range(tries):
        try:
            r = requests.get(safe, headers=_UA, timeout=120)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return dest
        except requests.RequestException as err:
            if attempt == tries - 1:
                raise
            print(f"[retry {attempt + 1}] {url}: {err}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


# ------------------------------------------------------------------ ANAC

_DMS_RE = re.compile(
    r"""^\s*(?P<d>\d+(?:[.,]\d+)?)\s*[°º]\s*"""
    r"""(?:(?P<m>\d+(?:[.,]\d+)?)\s*['’]\s*)?"""
    r"""(?:(?P<s>\d+(?:[.,]\d+)?)\s*["”]\s*)?"""
    r"""(?P<h>[NSEWO])?\s*$""",
    re.IGNORECASE,
)


def _coord_decimal(v) -> float | None:
    """Converte latitude/longitude da ANAC: float simples ou DMS (09°52'06\"S)."""
    if pd.isna(v):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace(",", ".")
    try:
        return float(s)
    except ValueError:
        pass
    m = _DMS_RE.match(s)
    if not m:
        return None
    d = float(m.group("d"))
    dec = d + (float(m.group("m") or 0) / 60) + (float(m.group("s") or 0) / 3600)
    hemi = (m.group("h") or "").upper()
    if hemi in ("S", "W", "O"):
        dec = -dec
    return dec


def _read_anac(csv_path: Path) -> pd.DataFrame:
    df = None
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(csv_path, sep=";", encoding=enc, dtype=str)
            break
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    if df is None:
        raise RuntimeError(f"não consegui ler {csv_path} (encoding?)")
    df.columns = [str(c).strip().lstrip("﻿") for c in df.columns]
    up = {c.upper(): c for c in df.columns}

    lat_col = next((up[c] for c in up if "LATGEOPOINT" in c), None) or next(
        (up[c] for c in up if c.startswith("LATITUDE")), None
    )
    lon_col = next((up[c] for c in up if "LONGEOPOINT" in c), None) or next(
        (up[c] for c in up if c.startswith("LONGITUDE")), None
    )
    if lat_col is None or lon_col is None:
        raise RuntimeError(f"colunas de coordenada não encontradas em {csv_path}: {list(df.columns)}")

    nome_col = next((up[c] for c in up if c == "NOME"), None)
    out = pd.DataFrame(
        {
            "lon": df[lon_col].map(_coord_decimal),
            "lat": df[lat_col].map(_coord_decimal),
            "nome": df[nome_col].fillna("") if nome_col else "",
        }
    )
    out = out.dropna(subset=["lon", "lat"])
    out = out[(out.lat.abs() <= 90) & (out.lon.abs() <= 180)]
    return out.reset_index(drop=True)


# ------------------------------------------------------------------ NYT


def _read_nyt_geojson(path: Path) -> pd.DataFrame:
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for f in data.get("features", []):
        coords = (f.get("geometry") or {}).get("coordinates") or []
        if len(coords) < 2:
            continue
        props = f.get("properties") or {}
        nome = next((props[k] for k in ("name", "nome", "airstrip", "id") if props.get(k)), "")
        rows.append({"lon": float(coords[0]), "lat": float(coords[1]), "nome": str(nome)})
    return pd.DataFrame(rows)


def _read_nyt_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    lat_col = next((c for k, c in cols.items() if "lat" in k), None)
    lon_col = next((c for k, c in cols.items() if "lon" in k or "lng" in k), None)
    if lat_col is None or lon_col is None:
        raise RuntimeError(f"colunas lat/lon não encontradas no CSV NYT: {list(df.columns)}")
    nome_col = next((c for k, c in cols.items() if k in ("name", "nome", "airstrip")), None)
    out = pd.DataFrame(
        {
            "lon": pd.to_numeric(df[lon_col], errors="coerce"),
            "lat": pd.to_numeric(df[lat_col], errors="coerce"),
            "nome": df[nome_col].fillna("") if nome_col else "",
        }
    )
    return out.dropna(subset=["lon", "lat"]).reset_index(drop=True)


# --------------------------------------------------------------- MapBiomas


def _read_mapbiomas(directory: Path) -> pd.DataFrame:
    files = sorted(p for p in directory.iterdir() if p.suffix.lower() in (".shp", ".gpkg", ".geojson"))
    if len(files) < 2:
        raise RuntimeError(
            f"--mapbiomas-dir precisa de 2 arquivos (registradas + não registradas); achei: {files}"
        )

    def _is_registered(path: Path) -> bool:
        n = path.name.lower()
        if any(k in n for k in ("registrada", "registrado")) and "nao" not in n and "não" not in n:
            return True
        return False

    reg_files = [f for f in files if _is_registered(f)]
    unreg_files = [f for f in files if not _is_registered(f)]
    if not reg_files or not unreg_files:
        raise RuntimeError(
            "não consegui classificar os shapefiles do MapBiomas por 'registrada'/"
            f"'não registrada' a partir dos nomes: {[f.name for f in files]}"
        )

    frames = []
    for path, registered in [(reg_files[0], True), (unreg_files[0], False)]:
        gdf = gpd.read_file(path).to_crs("EPSG:4326")
        if gdf.geometry.geom_type.isin(["Point", "MultiPoint"]).all():
            gdf["_pt"] = gdf.geometry
        else:
            gdf["_pt"] = gdf.geometry.centroid
        nome_col = next((c for c in gdf.columns if str(c).lower() in ("name", "nome", "nm_pista")), None)
        frames.append(
            pd.DataFrame(
                {
                    "lon": gdf["_pt"].x,
                    "lat": gdf["_pt"].y,
                    "registered": registered,
                    "nome": gdf[nome_col].astype(str) if nome_col else "",
                }
            )
        )
    out = pd.concat(frames, ignore_index=True)
    return out.dropna(subset=["lon", "lat"]).reset_index(drop=True)


# ------------------------------------------------------------------ main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", default="all",
                    choices=["all", "anac", "nyt", "mapbiomas"],
                    help="quais fontes baixar")
    ap.add_argument("--mapbiomas-dir", default=None,
                    help="pasta com os 2 shapefiles do MapBiomas Pistas de Pouso")
    ap.add_argument("--osm", action="store_true", help="também baixa OSM/Overpass (auxiliar)")
    args = ap.parse_args()

    config.RAW.mkdir(parents=True, exist_ok=True)
    config.LABELS.mkdir(parents=True, exist_ok=True)
    want = {"anac", "nyt", "mapbiomas"} if args.sources == "all" else {args.sources}

    if "anac" in want:
        for name, url in ANAC_FILES.items():
            csv_path = config.RAW / f"{name}.csv"
            _download(url, csv_path)
            df = _read_anac(csv_path)
            df.to_parquet(config.LABELS / f"{name}.parquet", index=False)
            print(f"{name}: {len(df)} aeródromos -> {config.LABELS / (name + '.parquet')}")

    if "nyt" in want:
        gj = config.RAW / "nyt_airstrips.geojson"
        _download(NYT_FILES["nyt_geojson"], gj)
        try:
            df = _read_nyt_geojson(gj)
        except Exception:
            csv_path = config.RAW / "nyt_airstrips.csv"
            _download(NYT_FILES["nyt_csv"], csv_path)
            df = _read_nyt_csv(csv_path)
        df.to_parquet(config.LABELS / "nyt.parquet", index=False)
        print(f"nyt: {len(df)} pistas -> {config.LABELS / 'nyt.parquet'}")

    if "mapbiomas" in want:
        if not args.mapbiomas_dir:
            print("[aviso] MapBiomas pulado: baixe os 2 shapefiles em "
                  "plataforma.brasil.mapbiomas.org (Infraestrutura → 6.1 Aeroviário) "
                  "e rode com --mapbiomas-dir <pasta>")
        else:
            df = _read_mapbiomas(Path(args.mapbiomas_dir))
            df.to_parquet(config.LABELS / "mapbiomas.parquet", index=False)
            print(f"mapbiomas: {len(df)} pistas "
                  f"({int(df.registered.sum())} registradas) -> {config.LABELS / 'mapbiomas.parquet'}")

    if args.osm:
        from .osm import fetch_osm_airstrips

        df = fetch_osm_airstrips()
        df.to_parquet(config.LABELS / "osm_airstrips.parquet", index=False)
        print(f"osm: {len(df)} feições -> {config.LABELS / 'osm_airstrips.parquet'}")


if __name__ == "__main__":
    main()

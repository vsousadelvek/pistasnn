"""Consulta auxiliar ao OpenStreetMap via Overpass — NÃO é fonte de rótulo.

O artigo não usa o OSM como fonte de rótulo (ver README); o módulo existe
para reproduzir a checagem de cobertura de aeródromos/pistas mapeadas pela
comunidade. Baixa aeródromos e pistas (aeroway = aerodrome/runway/airstrip)
dentro do bbox da Amazônia Legal e grava data/labels/osm_airstrips.parquet.
"""

from __future__ import annotations

import argparse

import geopandas as gpd
import pandas as pd
import requests

from .. import config

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
TIMEOUT_S = 180

QUERY = """
[out:json][timeout:{timeout}];
(
  node["aeroway"~"^(aerodrome|runway|airstrip)$"]({bbox});
  way["aeroway"~"^(aerodrome|runway|airstrip)$"]({bbox});
  relation["aeroway"~"^(aerodrome|runway|airstrip)$"]({bbox});
);
out center tags;
"""


def fetch_osm_airstrips(bbox: tuple[float, float, float, float] | None = None) -> pd.DataFrame:
    """Retorna DataFrame (lon, lat, aeroway, nome) com feições do OSM na área."""
    w, s, e, n = bbox or config.AMAZONIA_BBOX
    q = QUERY.format(timeout=TIMEOUT_S, bbox=f"{s},{w},{n},{e}")
    r = requests.post(OVERPASS_URL, data={"data": q}, timeout=TIMEOUT_S + 30)
    r.raise_for_status()
    elements = r.json().get("elements", [])

    rows = []
    for el in elements:
        geom = el.get("center") or el.get("geometry") or {}
        lon = el.get("lon", geom.get("lon"))
        lat = el.get("lat", geom.get("lat"))
        if lon is None or lat is None:
            continue
        tags = el.get("tags", {})
        rows.append(
            {
                "lon": float(lon),
                "lat": float(lat),
                "aeroway": tags.get("aeroway", ""),
                "nome": tags.get("name", ""),
                "osm_type": el.get("type", ""),
                "osm_id": el.get("id"),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(config.LABELS / "osm_airstrips.parquet"))
    args = ap.parse_args()

    df = fetch_osm_airstrips()
    if df.empty:
        raise RuntimeError("Overpass não retornou feições — verifique a API/rede")
    gdf = gpd.GeoDataFrame(
        df, geometry=gpd.points_from_xy(df.lon, df.lat), crs="EPSG:4326"
    )
    gdf.to_parquet(args.out)
    print(f"{len(df)} feições OSM -> {args.out}")
    print(df.aeroway.value_counts().to_string())


if __name__ == "__main__":
    main()

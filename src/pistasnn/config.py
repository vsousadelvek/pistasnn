"""Configuração central do projeto (caminhos, área de estudo, hiperparâmetros de dados)."""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- diretórios
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
LABELS = DATA / "labels"
CHIPS = DATA / "chips"
RESULTS = ROOT / "results"

for _d in (RAW, LABELS, CHIPS, RESULTS):
    _d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------ área de estudo
# Retângulo envolvente da Amazônia Legal (min_lon, min_lat, max_lon, max_lat),
# EPSG:4326. Se data/raw/amazonia_legal.gpkg existir (limite IBGE), ele refina
# a amostragem de negativos; o bbox é o fallback.
AMAZONIA_BBOX = (-73.99, -18.04, -43.95, 5.27)
AMAZONIA_POLY = RAW / "amazonia_legal.gpkg"

# ----------------------------------------------------------------- Sentinel-2
STAC_URL = "https://earth-search.aws.element84.com/v1"
S2_COLLECTION = "sentinel-2-l2a"
# chaves de asset do Earth Search v1 -> B02, B03, B04, B08 (10 m)
BANDS = ("blue", "green", "red", "nir")
CHIP_SIZE = 128                       # 128 px × 10 m = 1,28 km de lado
DATE_RANGE = "2024-06-01/2024-09-30"  # estação seca amazônica (menos nuvens)
MAX_SCENE_CLOUD = 40.0                # filtro grosso na busca STAC (%)
MAX_CHIP_INVALID = 0.20               # fração máx. de nuvem/sombra/nodata no chip
# classes do SCL consideradas inválidas: 0 nodata, 1 saturado, 3 sombra de
# nuvem, 8 nuvem média prob., 9 nuvem alta prob., 10 cirrus
SCL_INVALID = (0, 1, 3, 8, 9, 10)

# ----------------------------------------------------------------- amostragem
NEG_POS_RATIO = 3         # negativos aleatórios por positivo
HARD_NEG_RATIO = 1        # negativos "vizinhos" (3–8 km de uma pista) por positivo
MIN_DIST_NEG_M = 2_000.0  # distância mínima de qualquer negativo a qualquer pista
DEDUP_DIST_M = 750.0      # raio de deduplicação de pistas entre fontes
BLOCK_DEG = 1.0           # bloco do split espacial (graus)
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}

SEED = 42

# CRS métrico para distâncias: SIRGAS 2000 / Brazil Polyconic
CRS_METRIC = "EPSG:5880"

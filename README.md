# pistasnn — Detecção de pistas de pouso clandestinas na Amazônia com SNNs

Pipeline reproduzível para detectar pistas de pouso em imagens Sentinel-2 (10 m) na
Amazônia Legal usando **Spiking Neural Networks** (snnTorch), com baseline CNN
equivalente, treinado exclusivamente com **dados públicos**:

- **Rótulos positivos**: pistas mapeadas pelo MapBiomas (registradas e não
  registradas), pistas ilegais da investigação NYT/The Intercept (Earth
  Genome) e aeródromos registrados na ANAC. (O módulo OSM/Overpass existe em
  `src/pistasnn/data/osm.py`, mas não é usado como fonte de rótulo no artigo.)
- **Verificação de clandestinidade**: pista detectada que não consta no cadastro
  de aeródromos da ANAC ⇒ candidata a pista não registrada (clandestina).
- **Imagens**: Sentinel-2 L2A via STAC (Element84 Earth Search, acesso anônimo).

## Pipeline

```powershell
# 0. ambiente
python -m uv venv .venv --python 3.12
python -m uv pip install -p .venv -e .

# 1. baixar rótulos públicos (ANAC, NYT/Intercept; MapBiomas requer download
#    manual na plataforma — ver "Dados e fontes" — e --mapbiomas-dir)
.venv\Scripts\python -m pistasnn.data.download_labels --mapbiomas-dir data\raw\mapbiomas

# 2. construir amostras (positivos + negativos estratificados, split espacial)
.venv\Scripts\python -m pistasnn.data.sampling

# 3. baixar chips Sentinel-2 (128×128 px, B02/B03/B04/B08, estação seca)
.venv\Scripts\python -m pistasnn.data.s2chips

# 4. treinar (SNN e baseline ANN)
.venv\Scripts\python -m pistasnn.train --model snn
.venv\Scripts\python -m pistasnn.train --model ann

# 5. avaliar no conjunto de teste + estimativa de energia
.venv\Scripts\python -m pistasnn.eval --model snn
.venv\Scripts\python -m pistasnn.eval --model ann
```

## Estrutura

```
src/pistasnn/       código-fonte (dados, modelos, treino, avaliação, energia)
data/               dados baixados/gerados (fora do git; regenerável)
results/            métricas, figuras e checkpoints por experimento
paper/              manuscrito (LaTeX)
```

## Divisão treino/val/teste

Split **espacial em blocos de 1°×1°** (não aleatório por amostra) para evitar
vazamento entre chips vizinhos da mesma região.

## Dados e fontes

Código sob licença MIT (arquivo `LICENSE`). Todos os dados são públicos e
baixados em tempo de execução das fontes originais — este repositório não os
redistribui; os scripts os reconstroem.

| Fonte | Uso no pipeline | Acesso | Licença |
|---|---|---|---|
| **MapBiomas — Pistas de Pouso** (Solved/MapBiomas, v2.1) | Polígonos de pistas registradas e não registradas na Amazônia Legal (interpretação visual de imagem de alta resolução; referência 2024) | [plataforma.brasil.mapbiomas.org](https://plataforma.brasil.mapbiomas.org/) → Camadas adicionais → Infraestrutura → 6.1 Aeroviário | CC BY-SA |
| **ANAC — dados abertos** | Listas de aeródromos públicos e privados (CSV/JSON) — referência de "pista registrada" | [sistemas.anac.gov.br/dadosabertos/Aerodromos](https://sistemas.anac.gov.br/dadosabertos/Aerodromos/) | dados abertos gov.br |
| **NYT/Intercept — Earthrise Media** | 1.269 pistas clandestinas verificadas em reportagem (CSV/GeoJSON) | [github.com/earthrise-media/mining-detector → `data/airstrips`](https://github.com/earthrise-media/mining-detector/tree/main/data/airstrips) | CC BY 4.0 |
| **Sentinel-2 L2A (Copernicus/ESA)** | Chips de 10 m, bandas B02/B03/B04/B08 — via STAC | [earth-search.aws.element84.com/v1](https://earth-search.aws.element84.com/v1) | termos Copernicus |
| **OpenStreetMap** | Módulo de apoio (`osm.py`); não é fonte de rótulo no artigo | Overpass API | ODbL |

Citações sugeridas:

- MapBiomas: `Projeto MapBiomas — Mapa de Pistas de Pouso da Amazônia (v2.1),
  acessado em <data> via plataforma.brasil.mapbiomas.org`
- NYT/Intercept: `The Intercept Brasil & The New York Times (2022). Pistas
  clandestinas na Amazônia Legal — dados via Earthrise Media
  (github.com/earthrise-media/mining-detector, CC BY 4.0)`
- ANAC: `ANAC. Listas de aeródromos públicos e privados — dados abertos (CSV/JSON)`
- Sentinel-2: `Copernicus Sentinel-2, European Space Agency (dados via
  Element84 Earth Search STAC)`

## Energia (SNN vs ANN)

Estimativa padrão da literatura: MACs densos × 4,6 pJ (ANN) vs SynOps
(spikes × fan-out) × 0,9 pJ (SNN), custos de operação em 45 nm (Horowitz, ISSCC 2014).

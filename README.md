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

# 1. baixar rótulos públicos (ANAC, OSM, MapBiomas)
.venv\Scripts\python -m pistasnn.data.download_labels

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

## Licenças e dados de terceiros

Código sob licença MIT (arquivo `LICENSE`). Os dados usados são de terceiros,
baixados em tempo de execução das fontes originais e sujeitos às suas
licenças: MapBiomas (CC-BY), NYT/Intercept via Earth Genome (CC BY 4.0),
ANAC (dados abertos gov.br) e Sentinel-2 (termos Copernicus). Este
repositório não redistribui esses dados; os scripts os reconstroem.

## Energia (SNN vs ANN)

Estimativa padrão da literatura: MACs densos × 4,6 pJ (ANN) vs SynOps
(spikes × fan-out) × 0,9 pJ (SNN), custos de operação em 45 nm (Horowitz, ISSCC 2014).

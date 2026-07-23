"""Mapa de demonstração (CPU) — roda em paralelo à fila de ablação (GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import log, run  # noqa: E402

log("========== MAPA iniciado ==========")
run("mapa de demonstracao", ["-m", "pistasnn.inference", "--device", "cuda"], retries=2)
log("MAPA COMPLETO")

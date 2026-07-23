"""Somente as 3 células extras da revisão (as sementes rodam na nuvem)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import log, run  # noqa: E402
from run_review import pick_extra_cells  # noqa: E402

log("========== CELULAS (local) iniciadas ==========")
for nome, (lo, la) in pick_extra_cells().items():
    run(f"celula {nome}",
        ["-m", "pistasnn.inference", "--device", "cuda", "--name", nome, f"--cell={lo},{la}"],
        retries=2)
log("CELULAS COMPLETAS")

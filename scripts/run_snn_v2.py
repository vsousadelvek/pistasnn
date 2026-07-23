"""SNN v2: fp32 + LIF treinável (beta/limiar) + schedule mais longo.

Escreve no MESMO results/run_all.log para reaproveitar o monitoramento.
Saída em results/snn-v2 (a v1 em results/snn fica preservada).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import log, run  # noqa: E402

ARGS_TREINO = [
    "-m", "pistasnn.train", "--model", "snn", "--tag", "v2",
    "--no-amp", "--learnable", "--epochs", "60", "--patience", "15", "--resume",
]

log("========== SNN v2 (fp32, LIF treinável, 60 épocas) ==========")
if run("treino SNN-v2", ARGS_TREINO, retries=1):
    run("eval SNN-v2", ["-m", "pistasnn.eval", "--model", "snn", "--tag", "v2"], retries=1)
log("SNN-V2 COMPLETO")

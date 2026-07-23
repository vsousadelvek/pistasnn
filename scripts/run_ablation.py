"""Fila de ablação da SNN — atribuição de ganho e curva de T.

Ordem (barato -> caro):
1. bf16  : receita v2 em bf16 (isola fp32 vs LIF treinável na explicação do ganho)
2. t2/t6/t8: curva acurácia × energia × latência em T (fp32 + LIF treinável)

Tudo com --resume (retomável), saídas em results/snn-<tag>, runs no W&B,
log compartilhado em results/run_all.log (mesmo monitoramento).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import ROOT, log, run  # noqa: E402

BASE = ["--learnable", "--epochs", "60", "--patience", "15", "--resume"]
RUNS = [
    ("bf16", ["--tag", "bf16", "--T", "4", *BASE]),               # sem --no-amp
    ("t2", ["--tag", "t2", "--T", "2", "--no-amp", *BASE]),
    # T alto multiplica a memória de ativações (fp32): batch reduzido p/ caber em 12 GB
    ("t6", ["--tag", "t6", "--T", "6", "--no-amp", "--batch-size", "32", *BASE]),
    ("t8", ["--tag", "t8", "--T", "8", "--no-amp", "--batch-size", "32", *BASE]),
]

log("========== ABLACAO iniciada ==========")
for tag, targs in RUNS:
    if run(f"treino SNN-{tag}", ["-m", "pistasnn.train", "--model", "snn", *targs], retries=1):
        run(f"eval SNN-{tag}", ["-m", "pistasnn.eval", "--model", "snn", "--tag", tag], retries=1)

run("comparacao", [str(ROOT / "scripts" / "compare.py")])
log("ABLACAO COMPLETA")

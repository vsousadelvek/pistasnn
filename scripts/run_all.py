"""Orquestrador do experimento completo — independente da sessão do Claude Code.

Executa em sequência, com retry e log em results/run_all.log:
chips Sentinel-2 (resumável) -> treino ANN -> eval ANN -> treino SNN ->
eval SNN -> comparação -> figuras.

Cada etapa é um subprocesso do venv; treinos usam --resume (checkpoint por
época), então repetir este script NUNCA perde progresso.
"""

from __future__ import annotations

import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
LOG = ROOT / "results" / "run_all.log"
LOG.parent.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(desc: str, args: list[str], retries: int = 0) -> bool:
    for attempt in range(retries + 1):
        log(f"INICIO {desc} (tentativa {attempt + 1}/{retries + 1})")
        with LOG.open("a", encoding="utf-8") as f:
            p = subprocess.run([PY, "-u", *args], stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
        if p.returncode == 0:
            log(f"OK {desc}")
            return True
        log(f"FALHA {desc} (rc={p.returncode})")
        time.sleep(60)
    log(f"ABORTADO {desc}")
    return False


def main() -> None:
    log("========== run_all iniciado ==========")

    # chips: 3 tentativas; se a rede falhar de vez, treina com o que houver
    if not run("chips", ["-m", "pistasnn.data.s2chips", "--workers", "16"], retries=3):
        log("AVISO: chips incompletos — seguindo com os existentes")

    if run("treino ANN", ["-m", "pistasnn.train", "--model", "ann", "--resume"], retries=1):
        run("eval ANN", ["-m", "pistasnn.eval", "--model", "ann"], retries=1)

    if run("treino SNN", ["-m", "pistasnn.train", "--model", "snn", "--resume"], retries=1):
        run("eval SNN", ["-m", "pistasnn.eval", "--model", "snn"], retries=1)

    run("comparacao", [str(ROOT / "scripts" / "compare.py")])
    run("figuras", [str(ROOT / "scripts" / "figures.py")])
    log("EXPERIMENTO COMPLETO")


if __name__ == "__main__":
    main()

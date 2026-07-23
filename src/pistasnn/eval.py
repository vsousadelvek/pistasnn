"""Avaliação no conjunto de teste: métricas, limiar ótimo (do val) e energia."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from . import config, energy
from .dataset import ChipsDataset
from .train import build_model


@torch.no_grad()
def _predict(model, loader, device, record_stats: bool = False):
    model.eval()
    probs, labels = [], []
    rates_acc, n_acc = None, 0
    for x, y in loader:
        x = x.to(device)
        if record_stats:
            logits = model(x, record_stats=True)
            r = np.array(model.last_input_rates)
            rates_acc = r * len(x) if rates_acc is None else rates_acc + r * len(x)
            n_acc += len(x)
        else:
            logits = model(x)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.numpy())
    rates = (rates_acc / n_acc).tolist() if rates_acc is not None else None
    return np.concatenate(probs), np.concatenate(labels), rates


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=("snn", "ann", "mnv3"), required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--tag", default="", help="sufixo do diretório (deve casar com o --tag do treino)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = config.RESULTS / (args.model + (f"-{args.tag}" if args.tag else ""))
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    targs = ckpt["args"]
    model = build_model(
        args.model, targs.get("T", 4), targs.get("beta", 0.95), targs.get("learnable", False)
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])

    dl_val = DataLoader(ChipsDataset("val"), batch_size=args.batch_size)

    # limiar que maximiza F1 no VAL (nunca no teste)
    p_val, y_val, _ = _predict(model, dl_val, device)
    grid = np.linspace(0.02, 0.98, 193)
    f1s = [f1_score(y_val, p_val >= t, zero_division=0) for t in grid]
    thr = float(grid[int(np.argmax(f1s))])

    is_snn = args.model == "snn"
    ds_test = ChipsDataset("test")
    dl_test = DataLoader(ds_test, batch_size=args.batch_size)
    p, y, rates = _predict(model, dl_test, device, record_stats=is_snn)
    pred = p >= thr

    # predições por amostra (para análise de clandestinidade por categoria)
    import pandas as pd

    pd.DataFrame({"id": ds_test.df.id, "prob": p, "label": y.astype(int)}).to_parquet(
        out_dir / "test_predictions.parquet", index=False
    )

    metrics = {
        "model": args.model,
        "n_test": int(len(y)),
        "threshold": thr,
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "confusion": confusion_matrix(y, pred).tolist(),
        "n_params": ckpt.get("n_params"),
        "epoch": ckpt.get("epoch"),
    }

    if is_snn:
        metrics["energy"] = energy.snn_energy(rates, targs.get("T", 4))
    elif args.model == "ann":
        metrics["energy"] = energy.ann_energy()

    (out_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=1))

    # publica as métricas de teste no MESMO run de treino do W&B (se houver)
    wandb_id = ckpt.get("wandb_id")
    if wandb_id:
        try:
            import wandb

            from .train import _wandb_mode

            run = wandb.init(
                project="pistasnn", id=wandb_id, resume="allow",
                mode=_wandb_mode(), dir=str(config.RESULTS),
            )
            run.summary.update({f"test/{k}": v for k, v in metrics.items() if isinstance(v, (int, float))})
            if "energy" in metrics:
                run.summary["test/energy_uJ"] = metrics["energy"]["energy_J"] * 1e6
            run.finish()
        except Exception as err:  # noqa: BLE001 — rastreamento nunca bloqueia a avaliação
            print(f"[aviso] W&B indisponível no eval: {err}")

    print(json.dumps({k: v for k, v in metrics.items() if k not in ("confusion", "energy")}, indent=1))
    print(f"confusion [[tn,fp],[fn,tp]]: {metrics['confusion']}")
    if "energy" in metrics:
        print(f"energia estimada/inferência: {metrics['energy']['energy_J'] * 1e6:.2f} µJ")

    # curvas ROC e PR
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    for name, (xx, yy, xl, yl) in {
        "roc": (fpr, tpr, "FPR", "TPR"),
        "pr": (rec, prec, "Recall", "Precisão"),
    }.items():
        fig, ax = plt.subplots(figsize=(4, 4), dpi=150)
        ax.plot(xx, yy)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(f"{args.model.upper()} — {name.upper()}")
        fig.tight_layout()
        fig.savefig(out_dir / f"{name}.png")
        plt.close(fig)


if __name__ == "__main__":
    main()

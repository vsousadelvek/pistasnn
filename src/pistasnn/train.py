"""Treinamento da SNN ou do baseline ANN sobre os chips Sentinel-2.

Segurança por época:
- last.pt salvo ATOMICAMENTE ao fim de cada época (modelo + otimizador +
  scheduler + histórico + estado do early stopping) — nada se perde em queda
  de energia/interrupção;
- --resume retoma exatamente de onde parou (inclusive o mesmo run do W&B);
- guarda anti-NaN: batch com loss não finita é pulado; 50 ocorrências abortam.

Rastreamento: cada treino vira um run no Weights & Biases (wandb.ai), projeto
"pistasnn" — modo online se houver credencial (WANDB_API_KEY ou `wandb login`
prévio), senão OFFLINE (sincronizável depois com `wandb sync`).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

from . import config
from .dataset import ChipsDataset, seed_worker
from .models.ann import CNNBaseline
from .models.snn import SpikingCNN


def build_model(name: str, T: int, beta: float, learnable: bool = False) -> torch.nn.Module:
    if name == "snn":
        return SpikingCNN(T=T, beta=beta, learnable=learnable)
    if name == "ann":
        return CNNBaseline()
    if name == "mnv3":
        from .models.mobilenet import MobileNetV3Small4ch

        return MobileNetV3Small4ch()
    raise ValueError(name)


def _wandb_mode() -> str:
    if os.environ.get("WANDB_MODE"):
        return os.environ["WANDB_MODE"]
    if os.environ.get("WANDB_API_KEY"):
        return "online"
    for f in (Path.home() / "_netrc", Path.home() / ".netrc"):
        try:
            if f.exists() and "api.wandb.ai" in f.read_text():
                return "online"
        except OSError:
            pass
    return "offline"


def init_wandb(args, extra_cfg: dict, run_id: str | None):
    """Retorna o run do W&B ou None (sem wandb instalado / --no-wandb)."""
    if getattr(args, "no_wandb", False):
        return None
    try:
        import wandb
    except ImportError:
        print("[aviso] wandb não instalado — seguindo sem rastreamento")
        return None
    mode = _wandb_mode()
    base = args.model + (f"-{args.tag}" if getattr(args, "tag", "") else "")
    run = wandb.init(
        project="pistasnn",
        name=f"{base}-T{args.T}" if args.model == "snn" else base,
        id=run_id,
        resume="allow" if run_id else None,
        mode=mode,
        config={**vars(args), **extra_cfg},
        dir=str(config.RESULTS),
    )
    if mode == "offline":
        print("[wandb] sem credencial — modo OFFLINE; depois de `wandb login`, "
              f"sincronize com: wandb sync {config.RESULTS / 'wandb' / 'latest-run'}")
    return run


def _atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


@torch.no_grad()
def evaluate(model, loader, device, amp: bool = False) -> dict:
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            logits = model(x.to(device, non_blocking=True))
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels.append(y.numpy())
    p = np.concatenate(probs)
    y = np.concatenate(labels)
    return {
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        "f1@0.5": float(f1_score(y, p >= 0.5, zero_division=0)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=("snn", "ann", "mnv3"), required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--beta", type=float, default=0.95)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-amp", action="store_true", help="desliga autocast bf16")
    ap.add_argument("--no-wandb", action="store_true", help="desliga o W&B")
    ap.add_argument("--resume", action="store_true", help="retoma de results/<model>/last.pt")
    ap.add_argument("--learnable", action="store_true", help="beta e limiar do LIF treináveis (PLIF)")
    ap.add_argument("--tag", default="", help="sufixo do diretório de saída (ex.: v2 -> results/snn-v2)")
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp

    ds_train = ChipsDataset("train", augment=True)
    ds_val = ChipsDataset("val")
    dl_kw = dict(
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        worker_init_fn=seed_worker,
    )
    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, drop_last=True, **dl_kw)
    dl_val = DataLoader(ds_val, batch_size=64, shuffle=False, **dl_kw)

    model = build_model(args.model, args.T, args.beta, args.learnable).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    pos_weight = torch.tensor(ds_train.pos_weight(), device=device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    run_name = args.model + (f"-{args.tag}" if args.tag else "")
    out_dir = config.RESULTS / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    last_path = out_dir / "last.pt"

    start_epoch, best_auc, best_epoch, history = 0, -1.0, -1, []
    wandb_id, nan_batches = None, 0
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch = ck["epoch"] + 1
        best_auc, best_epoch = ck["best_auc"], ck["best_epoch"]
        history = ck["history"]
        wandb_id = ck.get("wandb_id")
        nan_batches = ck.get("nan_batches", 0)
        print(f"retomando da época {start_epoch} (melhor AUC {best_auc:.4f} na época {best_epoch})")

    run = init_wandb(args, {"n_params": n_params, "n_train": len(ds_train), "n_val": len(ds_val)}, wandb_id)
    if run is not None:
        wandb_id = run.id

    print(f"modelo={args.model} params={n_params:,} device={device} amp={use_amp} "
          f"train={len(ds_train)} val={len(ds_val)} pos_weight={pos_weight.item():.2f}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, losses = time.time(), []
        for x, y in dl_train:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                nan_batches += 1
                if nan_batches > 50:
                    raise RuntimeError("50+ batches com loss não finita — treino abortado")
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        sched.step()

        val = evaluate(model, dl_val, device, use_amp)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)) if losses else float("nan"),
            "val_auc": val["auc"],
            "val_f1": val["f1@0.5"],
            "secs": round(time.time() - t0, 1),
            "lr": sched.get_last_lr()[0],
            "nan_batches": nan_batches,
        }
        history.append(row)
        (out_dir / "history.json").write_text(json.dumps(history, indent=1))
        if run is not None:
            run.log(row, step=epoch)

        marker = ""
        if val["auc"] > best_auc:
            best_auc, best_epoch = val["auc"], epoch
            _atomic_save(
                {
                    "state_dict": model.state_dict(),
                    "args": vars(args),
                    "epoch": epoch,
                    "val": val,
                    "n_params": n_params,
                    "wandb_id": wandb_id,
                },
                out_dir / "best.pt",
            )
            marker = " *"

        # checkpoint de segurança da época (sempre, atômico)
        _atomic_save(
            {
                "state_dict": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": epoch,
                "best_auc": best_auc,
                "best_epoch": best_epoch,
                "history": history,
                "args": vars(args),
                "wandb_id": wandb_id,
                "nan_batches": nan_batches,
            },
            last_path,
        )

        print(f"[{epoch:03d}] loss={row['train_loss']:.4f} val_auc={val['auc']:.4f} "
              f"val_f1={val['f1@0.5']:.4f} ({row['secs']}s){marker}")

        if epoch - best_epoch >= args.patience:
            print(f"early stop (melhor época: {best_epoch}, AUC={best_auc:.4f})")
            break

    if run is not None:
        run.summary["best_val_auc"] = best_auc
        run.summary["best_epoch"] = best_epoch
        run.finish()
    print(f"concluído: melhor val_auc={best_auc:.4f} em {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()

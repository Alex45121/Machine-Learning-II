"""Train an unpruned baseline model (patch Transformer or MLP) on one dataset.

    python -m src.train --dataset FordA --model transformer --seed 0
    python -m src.train --dataset FordA --model mlp --seed 0
    python -m src.train --quick                     # 2 epochs on a tiny subset, CPU is fine

Writes
    checkpoints/<dataset>_<model>_seed<k>.pt   best model by validation accuracy (gitignored)
    results/train/<dataset>_<model>_seed<k>.json   accuracies, sizes, history, environment

Other scripts can import the pieces:
    from src.train import evaluate, train, train_epoch
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.data import DATASETS, DEFAULT_DATA_DIR, load_dataset, make_dataloaders, quick_subset
from src.models import MODEL_KINDS, ModelConfig, build_model, count_params, save_checkpoint

ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="FordA", choices=DATASETS)
    p.add_argument("--model", default="transformer", choices=MODEL_KINDS)
    p.add_argument("--seed", type=int, default=0, help="model init + shuffle seed (the val split is fixed)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=30, help="stop after this many epochs without a better val acc")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=int, default=5, help="linear LR warmup before the cosine decay")
    p.add_argument("--width", type=int, default=128, help="keep a multiple of 64")
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--patch-len", type=int, default=16, help="chosen by the 11 Dec sweep")
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda")
    p.add_argument("--quick", action="store_true", help="64 samples per split, 2 epochs: a smoke test")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints"))
    p.add_argument("--results-dir", default=str(ROOT / "results" / "train"))
    p.add_argument("--name", default=None, help="file name for checkpoint and JSON (default: <dataset>_<model>_seed<k>)")
    return p.parse_args(argv)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def lr_factor(epochs: int, warmup: int):
    """LR multiplier per epoch: linear warmup from 1/warmup to 1, then cosine decay towards 0.

    Warmup keeps the first Transformer updates small, before the attention weights settle.
    """

    def f(epoch: int) -> float:  # epoch counts from 0
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(epochs - warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return f


def train_epoch(
    model: nn.Module, loader, opt: torch.optim.Optimizer, device: torch.device
) -> float:
    """One pass over `loader` with gradient clipping at 1.0. Returns the mean training loss."""
    model.train()
    loss_sum, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss_sum += loss.item() * y.numel()
        n += y.numel()
    return loss_sum / max(n, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module, loader, device: torch.device, dtype: torch.dtype = torch.float32
) -> dict[str, float]:
    """Accuracy and mean cross-entropy loss of `model` on every batch of `loader`.

    The inputs are cast to `dtype`, e.g. torch.float16 for a model that runs in fp16.
    """
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device, dtype), y.to(device)
        logits = model(x)
        loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return {"acc": correct / max(total, 1), "loss": loss_sum / max(total, 1)}


def env_info(device: torch.device) -> dict:
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": str(device),
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["capability"] = ".".join(map(str, torch.cuda.get_device_capability(device)))
    return info


def train(args: argparse.Namespace) -> dict:
    """Train one model, keep the best epoch by val accuracy, save checkpoint + JSON. Returns the JSON dict."""
    set_seed(args.seed)
    device = pick_device(args.device)
    epochs = 2 if args.quick else args.epochs

    # Pad to a multiple of patch_len so the series cuts into whole patches.
    # The MLP gets the same padding, so both models see identical inputs.
    ds = load_dataset(args.dataset, pad_to_multiple=args.patch_len, data_dir=args.data_dir)
    if args.quick:
        ds = quick_subset(ds, n_per_split=64, seed=0)
    loaders = make_dataloaders(ds, batch_size=args.batch_size, seed=args.seed)

    cfg = ModelConfig(
        kind=args.model,
        n_channels=ds.n_channels,
        length=ds.length,
        n_classes=ds.n_classes,
        width=args.width,
        depth=args.depth,
        patch_len=args.patch_len,
        n_heads=args.n_heads,
        dropout=args.dropout,
    )
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor(epochs, 0 if args.quick else args.warmup_epochs))

    tag = args.name or f"{args.dataset}_{args.model}_seed{args.seed}"
    if args.quick:
        tag += "_quick"
    ckpt_path = Path(args.checkpoint_dir) / f"{tag}.pt"
    best_acc, best_epoch, history = -1.0, -1, []
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, loaders["train"], opt, device)
        sched.step()

        val = evaluate(model, loaders["val"], device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_acc": val["acc"],
                "val_loss": val["loss"],
            }
        )
        print(f"epoch {epoch:3d}  train_loss {train_loss:.4f}  val_acc {val['acc']:.4f}")

        if val["acc"] > best_acc:
            best_acc, best_epoch = val["acc"], epoch
            save_checkpoint(ckpt_path, model, dataset=args.dataset, seed=args.seed, epoch=epoch)
        elif epoch - best_epoch >= args.patience:
            print(f"early stop: no better val acc since epoch {best_epoch}")
            break

    # Report test accuracy of the best epoch, not the last one.
    best = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best["state_dict"])
    test = evaluate(model, loaders["test"], device)

    result = {
        "dataset": args.dataset,
        "model": args.model,
        "seed": args.seed,
        "quick": args.quick,
        "config": asdict(cfg),
        "train_args": {
            k: getattr(args, k)
            for k in ["lr", "weight_decay", "warmup_epochs", "batch_size", "patience"]
        }
        | {"max_epochs": epochs},
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "val_acc": best_acc,
        "test_acc": test["acc"],
        "test_loss": test["loss"],
        "n_params": count_params(model),
        "n_params_prunable": count_params(model, only_prunable=True),
        "train_seconds": round(time.perf_counter() - start, 1),
        "checkpoint": str(ckpt_path),
        "env": env_info(device),
        "history": history,
    }
    out = Path(args.results_dir) / f"{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"best val_acc {best_acc:.4f} (epoch {best_epoch})  test_acc {test['acc']:.4f}  -> {out}")
    return result


def main(argv: list[str] | None = None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()

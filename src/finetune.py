"""The fine-tuning every pruning method runs after pruning, so all get the same training.

    from src.finetune import finetune
    finetune(pruned_model, train_loader, val_loader, finetune_epochs)

All parameters are trained with AdamW, the lr and weight decay of src/train.py and a
cosine schedule without warmup. The epoch with the best validation accuracy is kept;
epoch 0 is the model right after pruning, so fine-tuning never makes the model worse
on the validation set. Rules and reasons: docs/interface.md.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.train import evaluate, lr_factor, parse_args, train_epoch

_TRAIN_DEFAULTS = parse_args([])
FINETUNE_LR: float = _TRAIN_DEFAULTS.lr  # 1e-3, to be confirmed by the group
FINETUNE_WEIGHT_DECAY: float = _TRAIN_DEFAULTS.weight_decay


def finetune(
    model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, epochs: int
) -> None:
    """Train every parameter of `model` for `epochs` epochs, in place; keep the best epoch.

    Pruned weights only stay zero if the method keeps them out of training, e.g. with
    torch.nn.utils.prune masks (buffers, which the optimizer never changes) or by removing
    them. The model stays on its device.
    """
    if epochs == 0:
        return
    device = next(model.parameters()).device
    opt = torch.optim.AdamW(model.parameters(), lr=FINETUNE_LR, weight_decay=FINETUNE_WEIGHT_DECAY)
    # No warmup: the model is already trained.
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor(epochs, warmup=0))
    best_acc = evaluate(model, val_loader, device)["acc"]
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        train_epoch(model, train_loader, opt, device)
        sched.step()
        val_acc = evaluate(model, val_loader, device)["acc"]
        if val_acc > best_acc:
            best_acc, best_state = val_acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)

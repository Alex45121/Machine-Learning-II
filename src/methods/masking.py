"""Method 1: masking, global magnitude pruning with the mask kept in the forward pass.

    from src.methods import masking
    result = masking.prune(model, 0.9, loaders["train"], loaders["val"], FINETUNE_EPOCHS)
    plain = masking.make_permanent(result.model)  # plain nn.Linear layers, e.g. for SNACK

The weights with the smallest absolute value are removed, ranked over all layers in
prunable_linears() together. torch.nn.utils.prune stores each of these layers as
weight_orig and weight_mask and multiplies them on every forward pass, so the GPU still
does all the multiplications and the mask costs extra memory. That is the masked baseline
we measure, so the returned model keeps its masks.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.utils.prune as torch_prune
from torch.utils.data import DataLoader

from src.interface import (
    PrunedResult,
    check_prune_args,
    count_nonzero_weights,
    sparsity_from_counts,
)
from src.models import count_params, prunable_linears
from src.train import evaluate, lr_factor, parse_args, train_epoch


def prune(
    model: nn.Module,
    sparsity: float,
    train_loader: DataLoader,
    val_loader: DataLoader,
    finetune_epochs: int,
) -> PrunedResult:
    """Mask a copy of `model` to `sparsity`, then fine-tune it with the masks fixed.

    `model` itself is not changed.
    """
    check_prune_args(sparsity, finetune_epochs)
    dense_params = count_params(model, only_prunable=True)
    masked = copy.deepcopy(model)
    apply_global_mask(masked, sparsity)
    finetune(masked, train_loader, val_loader, finetune_epochs)
    nonzero_params = count_nonzero_weights(masked)
    return PrunedResult(
        model=masked,
        actual_sparsity=sparsity_from_counts(nonzero_params, dense_params),
        precision="fp32",
        nonzero_params=nonzero_params,
    )


def apply_global_mask(model: nn.Module, sparsity: float) -> None:
    """Mask the `sparsity` fraction of smallest weights over all prunable layers, in place."""
    weights = [(layer, "weight") for layer in prunable_linears(model).values()]
    torch_prune.global_unstructured(
        weights, pruning_method=torch_prune.L1Unstructured, amount=sparsity
    )


def finetune(
    model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, epochs: int
) -> None:
    """Train with the optimizer settings of src/train.py and keep the best epoch by val accuracy.

    The model right after pruning counts as epoch 0. The masks are buffers, not parameters,
    so the optimizer never changes them and pruned weights stay zero.
    """
    if epochs == 0:
        return
    device = next(model.parameters()).device
    defaults = parse_args([])
    opt = torch.optim.AdamW(model.parameters(), lr=defaults.lr, weight_decay=defaults.weight_decay)
    # No warmup: the model is already trained, only the pruned weights have to be made up for.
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


def make_permanent(model: nn.Module) -> nn.Module:
    """A copy of a masked model with each mask applied to its weights for good.

    The prunable layers of the copy are plain nn.Linear layers with the zeros in `weight`,
    and it gives the same predictions as `model`, which keeps its masks.
    """
    # A masked layer's `weight` is weight_orig * weight_mask with a gradient history, which
    # deepcopy refuses; give it a detached copy. prune.remove recomputes it from the mask.
    memo = {id(layer.weight): layer.weight.detach().clone() for layer in masked_layers(model)}
    plain = copy.deepcopy(model, memo)
    for layer in masked_layers(plain):
        torch_prune.remove(layer, "weight")
    return plain


def masked_layers(model: nn.Module) -> list[nn.Linear]:
    """The layers in prunable_linears(model) that still carry a mask."""
    return [layer for layer in prunable_linears(model).values() if torch_prune.is_pruned(layer)]

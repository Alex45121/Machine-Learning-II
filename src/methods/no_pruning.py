"""Reference method: no pruning. Copy this file to start a new method.

    from src.methods import no_pruning
    result = no_pruning.prune(model, 0.0, loaders["train"], loaders["val"], FINETUNE_EPOCHS)

The model comes back unchanged, in fp32 and without fine-tuning. Its rows in the
results (target_sparsity 0) are the unpruned baseline every method is compared with.
`prune_fp16` is the same model in fp16: the baseline for 2:4, which only runs in fp16.
"""

from __future__ import annotations

import copy
from dataclasses import replace

import torch.nn as nn
from torch.utils.data import DataLoader

from src.interface import (
    PrunedResult,
    check_prune_args,
    count_nonzero_weights,
    sparsity_from_counts,
)
from src.models import count_params


def prune(
    model: nn.Module,
    sparsity: float,
    train_loader: DataLoader,
    val_loader: DataLoader,
    finetune_epochs: int,
) -> PrunedResult:
    """Return `model` as it is. `sparsity` must be 0.0; the loaders are not used."""
    check_prune_args(sparsity, finetune_epochs, allowed=(0.0,))
    dense_params = count_params(model, only_prunable=True)  # count before changing the model
    nonzero_params = count_nonzero_weights(model)
    return PrunedResult(
        model=model,
        actual_sparsity=sparsity_from_counts(nonzero_params, dense_params),
        precision="fp32",
        nonzero_params=nonzero_params,
    )


def prune_fp16(
    model: nn.Module,
    sparsity: float,
    train_loader: DataLoader,
    val_loader: DataLoader,
    finetune_epochs: int,
) -> PrunedResult:
    """An fp16 copy of `model`, without pruning or fine-tuning. `model` is not changed."""
    # Counted on the fp32 model: a weight that rounds to 0 in fp16 was not pruned.
    unpruned = prune(model, sparsity, train_loader, val_loader, finetune_epochs)
    return replace(unpruned, model=copy.deepcopy(model).half(), precision="fp16")

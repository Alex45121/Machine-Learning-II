"""Method 5: remove whole blocks whose loss hurts validation accuracy the least.

    from src.methods import layers
    result = layers.prune(model, 0.5, loaders["train"], loaders["val"], FINETUNE_EPOCHS)

Following Shortened LLaMA (Kim et al., 2024), blocks are removed iteratively from
`model.blocks`: at each step, every remaining block is tentatively dropped and evaluated
on `val_loader`, and the block whose removal keeps the highest validation accuracy
(tie-broken by lowest validation loss) is permanently deleted.

Because whole blocks go in large steps (e.g. 25% per block for a 4-block model), at
least one block is always kept and `actual_sparsity` reports what was reached.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.finetune import finetune
from src.interface import (
    PrunedResult,
    check_prune_args,
    count_nonzero_weights,
    sparsity_from_counts,
)
from src.models import count_params
from src.train import evaluate


def num_blocks_to_remove(depth: int, sparsity: float) -> int:
    """Closest number of blocks to remove for `sparsity`, keeping at least 1 block."""
    if depth <= 1 or sparsity <= 0.0:
        return 0
    raw = round(sparsity * depth)
    return max(1, min(raw, depth - 1))


def _pick_block_to_drop(
    model: nn.Module, val_loader: DataLoader, device: torch.device
) -> int:
    """Return the index in `model.blocks` whose removal gives the best val score."""
    orig_blocks = model.blocks
    best_idx = 0
    best_key = (-1.0, float("-inf"))  # (maximize val acc, maximize -val loss)
    for idx in range(len(orig_blocks)):
        model.blocks = nn.ModuleList(
            block for i, block in enumerate(orig_blocks) if i != idx
        )
        metrics = evaluate(model, val_loader, device)
        key = (metrics["acc"], -metrics["loss"])
        if key > best_key:
            best_key = key
            best_idx = idx
    model.blocks = orig_blocks
    return best_idx


def prune(
    model: nn.Module,
    sparsity: float,
    train_loader: DataLoader,
    val_loader: DataLoader,
    finetune_epochs: int,
) -> PrunedResult:
    """Remove whole blocks from a copy of `model`, then fine-tune with src.finetune.

    `model` itself is not changed. Never touches the test set.
    """
    check_prune_args(sparsity, finetune_epochs)
    dense_params = count_params(model, only_prunable=True)
    pruned = copy.deepcopy(model)
    device = next(pruned.parameters()).device

    n_remove = num_blocks_to_remove(len(pruned.blocks), sparsity)
    for _ in range(n_remove):
        drop_idx = _pick_block_to_drop(pruned, val_loader, device)
        del pruned.blocks[drop_idx]

    finetune(pruned, train_loader, val_loader, finetune_epochs)
    nonzero_params = count_nonzero_weights(pruned)
    return PrunedResult(
        model=pruned,
        actual_sparsity=sparsity_from_counts(nonzero_params, dense_params),
        precision="fp32",
        nonzero_params=nonzero_params,
    )


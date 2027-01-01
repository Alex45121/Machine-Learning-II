"""Method 3: 2:4 sparsity, which NVIDIA GPUs since Ampere multiply in hardware.

    from src.methods import two_four
    result = two_four.prune(model, 0.5, loaders["train"], loaders["val"], FINETUNE_EPOCHS)

In every group of 4 neighbouring weights along a row, the 2 with the smallest absolute
value are removed. That is always 50%, so 0.5 is the only target this method accepts.

Steps: mask the weights 2:4, fine-tune in fp32 with src.finetune like every other method,
cast the whole model to fp16, then compress each layer in prunable_linears() with PyTorch's
CUTLASS backend. Compare the speed with the `no_pruning_fp16` rows, not with `no_pruning`:
fp16 makes a model faster by itself.

Needs a CUDA GPU with compute capability 8.0 or higher, and Linux (WSL2): PyTorch for
native Windows is built without the CUTLASS kernels. Details: docs/two_four.md.
"""

from __future__ import annotations

import copy
import sys

import torch
import torch.nn as nn
import torch.nn.utils.prune as torch_prune
from torch.utils.data import DataLoader

from src.finetune import finetune
from src.interface import (
    PrunedResult,
    check_prune_args,
    count_nonzero_weights,
    sparsity_from_counts,
)
from src.methods import masking
from src.models import count_params, prunable_linears

SPARSITY = 0.5
# Shapes the CUTLASS backend accepts in fp16 (out_features, in_features).
ROWS_MULTIPLE_OF = 32
COLUMNS_MULTIPLE_OF = 64


def prune(
    model: nn.Module,
    sparsity: float,
    train_loader: DataLoader,
    val_loader: DataLoader,
    finetune_epochs: int,
) -> PrunedResult:
    """2:4 prune and fine-tune a copy of `model`, then compress it. `model` is not changed."""
    check_prune_args(sparsity, finetune_epochs, allowed=(SPARSITY,))
    check_supported()  # fail before the fine-tuning, not after it
    dense_params = count_params(model, only_prunable=True)
    half = prune_to_fp16(model, train_loader, val_loader, finetune_epochs)
    nonzero_params = count_nonzero_weights(half)  # before compressing: counting needs dense
    return PrunedResult(
        model=compress(half),
        actual_sparsity=sparsity_from_counts(nonzero_params, dense_params),
        precision="fp16",
        nonzero_params=nonzero_params,
    )


def prune_to_fp16(
    model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, finetune_epochs: int
) -> nn.Module:
    """Everything except the compression: an fp16 copy with 2:4 zeros in plain nn.Linear layers."""
    masked = copy.deepcopy(model)
    for layer in prunable_linears(masked).values():
        torch_prune.custom_from_mask(layer, "weight", two_four_mask(layer.weight))
    finetune(masked, train_loader, val_loader, finetune_epochs)
    return masking.make_permanent(masked).half().eval()


def two_four_mask(weight: torch.Tensor) -> torch.Tensor:
    """1 for the 2 largest of every 4 neighbouring weights in a row, 0 for the other 2."""
    if weight.shape[-1] % 4:
        raise ValueError(f"2:4 needs a row length divisible by 4, got {tuple(weight.shape)}")
    groups = weight.detach().abs().reshape(-1, 4)
    keep = groups.topk(2, dim=1).indices
    return torch.zeros_like(groups).scatter_(1, keep, 1.0).reshape(weight.shape)


def compress(model: nn.Module) -> nn.Module:
    """Store the weight of every prunable layer as a CUTLASS 2:4 tensor, in place."""
    for layer in prunable_linears(model).values():
        compress_linear(layer)
    return model


def compress_linear(layer: nn.Linear) -> nn.Linear:
    """Compress one fp16 layer that already has 2:4 zeros, in place."""
    from torch.sparse import SparseSemiStructuredTensor, to_sparse_semi_structured

    rows, columns = layer.weight.shape
    if rows % ROWS_MULTIPLE_OF or columns % COLUMNS_MULTIPLE_OF:
        raise ValueError(
            f"2:4 in fp16 needs out_features divisible by {ROWS_MULTIPLE_OF} and in_features "
            f"by {COLUMNS_MULTIPLE_OF}, got {rows} and {columns}"
        )
    SparseSemiStructuredTensor._FORCE_CUTLASS = True  # cuSPARSELt was far slower (10 Dec check)
    weight = to_sparse_semi_structured(layer.weight.detach().contiguous())
    layer.weight = nn.Parameter(weight, requires_grad=False)
    return layer


def check_supported() -> None:
    """Raise RuntimeError with the reason if this computer cannot run 2:4 layers."""
    if sys.platform == "win32":
        raise RuntimeError("2:4 does not run in native Windows PyTorch; use WSL2.")
    if not torch.cuda.is_available():
        raise RuntimeError("2:4 needs a CUDA GPU; torch.cuda.is_available() is False.")
    capability = torch.cuda.get_device_capability()
    if capability < (8, 0):
        raise RuntimeError(f"2:4 needs compute capability 8.0 or higher, this GPU has {capability}.")

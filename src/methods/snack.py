"""Method 2: SNACK, truly sparse layers that store and multiply only the non-zero weights.

    from src.methods import snack
    result = snack.prune(model, 0.9, loaders["train"], loaders["val"], FINETUNE_EPOCHS)
    result = snack.from_masked(masked.model)  # masked = masking.prune(...), no new pruning

SNACK uses exactly the same weights as method 1 (masking): the proposal compares the two
to see what storing only the non-zeros buys. So `prune` lets the masking method prune and
fine-tune the model, then swaps every layer in prunable_linears() for a SNACK layer with
the same non-zero weights and bias. Methods 1 and 2 must therefore give the same
predictions (up to rounding); if they don't, there is a bug.

Needs a CUDA GPU and the compiled SNACK kernel (see docs/snack-setup.md). The SNACK clone
is found at ../snack-snn next to this repo, or at the path in the SNACK_REPO variable.
SNACK runs in fp32 only, and its layers are not nn.Linear, so this file counts its own
non-zero weights (count_nonzero_weights from src.interface would see none).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.interface import PrunedResult, check_prune_args, sparsity_from_counts
from src.methods import masking
from src.models import count_params, prunable_linears

ROOT = Path(__file__).resolve().parents[2]
SNACK_REPO = Path(os.environ.get("SNACK_REPO", ROOT.parent / "snack-snn")).resolve()


def _snack_class():
    """Import SNACK's layer class. Fails with a clear message if SNACK is missing."""
    if not torch.cuda.is_available():
        raise RuntimeError("SNACK needs a CUDA GPU; torch.cuda.is_available() is False.")
    if str(SNACK_REPO) not in sys.path:
        sys.path.insert(0, str(SNACK_REPO))
    try:
        from DST.initializers.uniform_initializer import UniformInitializer
        from DST.layers.Snack import Snack
    except ImportError as e:
        raise ImportError(
            f"Could not import SNACK from {SNACK_REPO}. Clone and compile it as in "
            "docs/snack-setup.md, or set SNACK_REPO to its folder."
        ) from e
    return Snack, UniformInitializer


def snack_layers(model: nn.Module) -> dict[str, nn.Module]:
    """The SNACK layers inside `model.blocks`, by name (the names prunable_linears had)."""
    Snack, _ = _snack_class()
    return {
        f"blocks.{name}": m for name, m in model.blocks.named_modules() if isinstance(m, Snack)
    }


def count_nonzero_snack(model: nn.Module) -> int:
    """Non-zero weights (biases excluded) of the SNACK layers in `model`."""
    with torch.no_grad():
        return sum(int(torch.count_nonzero(m.values)) for m in snack_layers(model).values())


def linear_to_snack(layer: nn.Linear, device: str = "cuda") -> nn.Module:
    """A SNACK layer with the same non-zero weights and bias as `layer`.

    Works for a plain nn.Linear with zeros in it and for one still pruned with
    torch.nn.utils.prune (layer.weight is then weight_orig * mask).
    """
    Snack, UniformInitializer = _snack_class()
    with torch.no_grad():
        weight = layer.weight.detach().float().to(device)  # (out, in)
        bias = (
            layer.bias.detach().float().to(device)
            if layer.bias is not None
            else torch.zeros(layer.out_features, device=device)
        )
        sparsity = 1.0 - torch.count_nonzero(weight).item() / weight.numel()
        snack = Snack(
            layer.in_features,
            layer.out_features,
            sparsity=min(sparsity, 0.999),  # SNACK only checks this is in [0, 1)
            dense_weight=weight.t().contiguous(),  # SNACK stores (in, out)
            initializer=UniformInitializer,  # required by Snack even with dense_weight
            device=device,
        )
        snack.bias.copy_(bias)  # SNACK starts with a random bias, not the layer's
    if snack.values.numel() == 0:
        # Global masking can remove every weight of a layer, and SNACK's kernel fails on an
        # empty one. Store a single 0 instead: the output is then exactly the bias.
        snack.indices_a = nn.Parameter(snack.indices_a.new_zeros(1), requires_grad=False)
        snack.indices_b = nn.Parameter(snack.indices_b.new_zeros(1), requires_grad=False)
        snack.values = nn.Parameter(snack.values.new_zeros(1))
    # SNACK recasts its indices to uint16 on every forward; do it once so timing is fair.
    snack.indices_a = nn.Parameter(snack.indices_a.to(torch.uint16), requires_grad=False)
    snack.indices_b = nn.Parameter(snack.indices_b.to(torch.uint16), requires_grad=False)
    return snack


def convert_to_snack(model: nn.Module, device: str = "cuda") -> nn.Module:
    """Replace every layer in prunable_linears(model) by its SNACK layer, in place."""
    model.to(device)
    for name, layer in prunable_linears(model).items():
        parent_name, _, child_name = name.rpartition(".")
        setattr(model.get_submodule(parent_name), child_name, linear_to_snack(layer, device))
    return model.eval()


def prune(
    model: nn.Module,
    sparsity: float,
    train_loader: DataLoader,
    val_loader: DataLoader,
    finetune_epochs: int,
) -> PrunedResult:
    """Prune and fine-tune with the masking method, then convert the layers to SNACK."""
    check_prune_args(sparsity, finetune_epochs)
    _snack_class()  # fail early, before fine-tuning, if there is no GPU or no SNACK
    masked = masking.prune(model, sparsity, train_loader, val_loader, finetune_epochs)
    return from_masked(masked.model)


def from_masked(masked_model: nn.Module) -> PrunedResult:
    """Convert a model masked by method 1 to SNACK, without pruning or fine-tuning again.

    Converts a copy with the masks made permanent, so `masked_model` keeps its masks and
    methods 1 and 2 can be measured with identical weights.
    """
    # Masking does not shrink layers, so this equals the count of the unpruned model.
    dense_params = count_params(masked_model, only_prunable=True)
    snack_model = convert_to_snack(masking.make_permanent(masked_model))

    nonzero_params = count_nonzero_snack(snack_model)
    return PrunedResult(
        model=snack_model,
        actual_sparsity=sparsity_from_counts(nonzero_params, dense_params),
        precision="fp32",
        nonzero_params=nonzero_params,
    )

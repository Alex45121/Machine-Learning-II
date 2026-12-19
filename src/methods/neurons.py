"""Method 4: structured neuron and attention-head removal with Torch-Pruning.

    from src.methods import neurons
    result = neurons.prune(model, 0.75, loaders["train"], loaders["val"], FINETUNE_EPOCHS)

Uses Torch-Pruning's DependencyGraph (Fang et al., 2023) to physically shrink linear
layers while keeping all connected dimensions consistent:

- PatchTransformer: prunes feed-forward hidden units (ff.fc1 out / ff.fc2 in) and
  whole attention heads (attn.q, k, v out / attn.out in), updating attn.n_heads.
  The residual stream width, `embed`, and `head` stay untouched.
- MLP: prunes hidden neurons between consecutive blocks (blocks[i].fc out /
  blocks[i+1].fc in). `embed` and `head` stay untouched.

Units are ranked globally by RMS L2 weight magnitude (which puts attention heads and
feed-forward neurons on the same scale regardless of group size), protecting at least
one head and one neuron per block so every block remains valid.
"""

from __future__ import annotations

import copy
import math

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
from src.models import MLP, PatchTransformer, count_params


def prune(
    model: nn.Module,
    sparsity: float,
    train_loader: DataLoader,
    val_loader: DataLoader,
    finetune_epochs: int,
) -> PrunedResult:
    """Structurally prune a copy of `model` to `sparsity` using Torch-Pruning, then fine-tune.

    `model` itself is not changed.
    """
    check_prune_args(sparsity, finetune_epochs)
    dense_params = count_params(model, only_prunable=True)
    target_remaining = round((1.0 - sparsity) * dense_params)

    pruned = copy.deepcopy(model)
    device = next(pruned.parameters()).device
    cfg = pruned.config
    example_inputs = torch.zeros(1, cfg.n_channels, cfg.length, device=device)

    if isinstance(pruned, PatchTransformer):
        _prune_transformer(pruned, example_inputs, target_remaining, dense_params)
    elif isinstance(pruned, MLP):
        _prune_mlp(pruned, example_inputs, target_remaining, dense_params)
    else:
        raise TypeError(f"Unsupported model type for neuron pruning: {type(pruned).__name__}")

    finetune(pruned, train_loader, val_loader, finetune_epochs)
    nonzero_params = count_nonzero_weights(pruned)
    return PrunedResult(
        model=pruned,
        actual_sparsity=sparsity_from_counts(nonzero_params, dense_params),
        precision="fp32",
        nonzero_params=nonzero_params,
    )


def _rms_norm(tensors: list[torch.Tensor]) -> float:
    """Root-mean-square magnitude across all elements in `tensors`."""
    total_sq = sum(float(t.detach().pow(2).sum().item()) for t in tensors)
    total_n = sum(t.numel() for t in tensors)
    return math.sqrt(total_sq / max(total_n, 1))


def _import_torch_pruning():
    try:
        import torch_pruning as tp
    except ImportError as exc:
        raise ImportError(
            "torch-pruning is required for src.methods.neurons. "
            "Install it with: pip install torch-pruning"
        ) from exc
    return tp


# --------------------------------------------------------------------------- Transformer


def _transformer_candidates(model: PatchTransformer) -> list[tuple[float, str, int, int, int]]:
    """Return prunable (score, kind, block_idx, unit_idx, param_cost) entries.

    Protects the single highest-scoring FF neuron and single highest-scoring attention
    head in every block so no block becomes degenerate.
    """
    candidates: list[tuple[float, str, int, int, int]] = []
    with torch.no_grad():
        for b_idx, block in enumerate(model.blocks):
            # Feed-forward hidden neurons
            fc1, fc2 = block.ff.fc1, block.ff.fc2
            ff_cost = fc1.in_features + fc2.out_features
            ff_scored = []
            for j in range(fc1.out_features):
                tensors = [fc1.weight[j], fc2.weight[:, j]]
                if fc1.bias is not None:
                    tensors.append(fc1.bias[j : j + 1])
                ff_scored.append((_rms_norm(tensors), "ff", b_idx, j, ff_cost))
            ff_scored.sort(key=lambda item: item[0])
            candidates.extend(ff_scored[:-1])  # keep at least 1 FF neuron

            # Attention heads
            attn = block.attn
            n_heads = attn.n_heads
            head_dim = attn.q.out_features // n_heads
            head_cost = (
                attn.q.in_features
                + attn.k.in_features
                + attn.v.in_features
                + attn.out.out_features
            ) * head_dim
            head_scored = []
            for h in range(n_heads):
                s, e = h * head_dim, (h + 1) * head_dim
                tensors = [
                    attn.q.weight[s:e],
                    attn.k.weight[s:e],
                    attn.v.weight[s:e],
                    attn.out.weight[:, s:e],
                ]
                for proj in (attn.q, attn.k, attn.v):
                    if proj.bias is not None:
                        tensors.append(proj.bias[s:e])
                head_scored.append((_rms_norm(tensors), "head", b_idx, h, head_cost))
            head_scored.sort(key=lambda item: item[0])
            candidates.extend(head_scored[:-1])  # keep at least 1 attention head

    candidates.sort(key=lambda item: item[0])
    return candidates


def _prune_transformer(
    model: PatchTransformer,
    example_inputs: torch.Tensor,
    target_remaining: int,
    dense_params: int,
) -> None:
    tp = _import_torch_pruning()
    candidates = _transformer_candidates(model)

    selected: list[tuple[float, str, int, int, int]] = []
    remaining = dense_params
    for item in candidates:
        if remaining <= target_remaining:
            break
        cost = item[4]
        after = remaining - cost
        if after < target_remaining and abs(after - target_remaining) >= abs(
            remaining - target_remaining
        ):
            # Removing a big unit (e.g. an attention head) would overshoot;
            # keep scanning in case smaller units (FF neurons) get closer.
            continue
        selected.append(item)
        remaining = after

    ff_to_prune: dict[int, list[int]] = {}
    heads_to_prune: dict[int, list[int]] = {}
    for _, kind, b_idx, u_idx, _ in selected:
        if kind == "ff":
            ff_to_prune.setdefault(b_idx, []).append(u_idx)
        else:
            heads_to_prune.setdefault(b_idx, []).append(u_idx)

    if not ff_to_prune and not heads_to_prune:
        return

    dg = tp.DependencyGraph().build_dependency(model, example_inputs=example_inputs)

    for b_idx, idxs in ff_to_prune.items():
        block = model.blocks[b_idx]
        group = dg.get_pruning_group(
            block.ff.fc1,
            tp.prune_linear_out_channels,
            idxs=sorted(idxs),
        )
        if dg.check_pruning_group(group):
            group.prune()

    for b_idx, head_idxs in heads_to_prune.items():
        attn = model.blocks[b_idx].attn
        orig_out = attn.q.out_features
        head_dim = orig_out // attn.n_heads
        chan_idxs = sorted(
            h * head_dim + d for h in head_idxs for d in range(head_dim)
        )
        for proj in (attn.q, attn.k, attn.v):
            if proj.out_features == orig_out:
                group = dg.get_pruning_group(
                    proj, tp.prune_linear_out_channels, idxs=chan_idxs
                )
                if dg.check_pruning_group(group):
                    group.prune()
        if attn.out.in_features == orig_out:
            group = dg.get_pruning_group(
                attn.out, tp.prune_linear_in_channels, idxs=chan_idxs
            )
            if dg.check_pruning_group(group):
                group.prune()
        attn.n_heads -= len(head_idxs)


# --------------------------------------------------------------------------- MLP


def _prune_mlp(
    model: MLP,
    example_inputs: torch.Tensor,
    target_remaining: int,
    dense_params: int,
) -> None:
    tp = _import_torch_pruning()
    depth = len(model.blocks)
    if depth < 2:
        return

    # Only intermediate boundaries (blocks[i].fc out <-> blocks[i+1].fc in) are pruned
    # so `embed` and `head` stay completely dense.
    scored: list[tuple[float, int, int]] = []
    with torch.no_grad():
        for i in range(depth - 1):
            fc_cur, fc_next = model.blocks[i].fc, model.blocks[i + 1].fc
            layer_scored = []
            for j in range(fc_cur.out_features):
                tensors = [fc_cur.weight[j], fc_next.weight[:, j]]
                if fc_cur.bias is not None:
                    tensors.append(fc_cur.bias[j : j + 1])
                layer_scored.append((_rms_norm(tensors), i, j))
            layer_scored.sort(key=lambda item: item[0])
            scored.extend(layer_scored[:-1])  # keep at least 1 neuron per layer

    scored.sort(key=lambda item: item[0])

    # Track live widths so each neuron's exact weight savings are accounted for.
    widths = [model.blocks[0].fc.in_features] + [b.fc.out_features for b in model.blocks]
    remaining = dense_params
    to_prune: dict[int, list[int]] = {}

    for _, i, j in scored:
        if remaining <= target_remaining:
            break
        cost = widths[i] + widths[i + 2]
        after = remaining - cost
        if after < target_remaining and abs(after - target_remaining) >= abs(
            remaining - target_remaining
        ):
            break
        to_prune.setdefault(i, []).append(j)
        widths[i + 1] -= 1
        remaining = after

    if not to_prune:
        return

    dg = tp.DependencyGraph().build_dependency(model, example_inputs=example_inputs)
    for i, idxs in to_prune.items():
        group = dg.get_pruning_group(
            model.blocks[i].fc,
            tp.prune_linear_out_channels,
            idxs=sorted(idxs),
        )
        if dg.check_pruning_group(group):
            group.prune()


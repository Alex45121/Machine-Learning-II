"""Tests for method 4, neuron and attention-head removal, in src/methods/neurons.py.

    pytest tests/test_neurons.py

Runs on the CPU with the fixtures from tests/conftest.py and at most one fine-tuning epoch.
"""

import inspect
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import src.train as train_mod
from src.data import TimeSeriesDataset
from src.interface import (
    TARGET_SPARSITIES,
    PrunedResult,
    PruneMethod,
    count_nonzero_weights,
    validate_row,
)
from src.methods import neurons
from src.models import ModelConfig, build_model, count_params, load_checkpoint
from tests.helpers import cpu_row


def prune_without_finetuning(
    model: nn.Module, loaders: dict[str, DataLoader], sparsity: float = 0.75
) -> PrunedResult:
    return neurons.prune(model, sparsity, loaders["train"], loaders["val"], finetune_epochs=0)


@pytest.mark.parametrize("sparsity", TARGET_SPARSITIES)
def test_actual_sparsity_is_close_to_target_transformer(
    model: nn.Module, loaders: dict[str, DataLoader], sparsity: float
) -> None:
    result = prune_without_finetuning(model, loaders, sparsity)

    assert result.actual_sparsity == pytest.approx(sparsity, abs=0.05)
    assert result.nonzero_params == count_nonzero_weights(result.model)
    assert result.precision == "fp32"
    assert count_params(result.model, only_prunable=True) == result.nonzero_params


@pytest.mark.parametrize("sparsity", TARGET_SPARSITIES)
def test_actual_sparsity_is_close_to_target_mlp(
    loaders: dict[str, DataLoader], sparsity: float
) -> None:
    cfg = ModelConfig(kind="mlp", n_channels=1, length=512, n_classes=2, width=256, depth=4)
    mlp = build_model(cfg).eval()
    result = prune_without_finetuning(mlp, loaders, sparsity)

    assert result.actual_sparsity == pytest.approx(sparsity, abs=0.05)
    assert result.nonzero_params == count_nonzero_weights(result.model)
    assert result.precision == "fp32"
    assert mlp.embed.weight.shape == result.model.embed.weight.shape
    assert mlp.head.weight.shape == result.model.head.weight.shape


def test_embed_head_and_input_model_unchanged(
    model: nn.Module, loaders: dict[str, DataLoader]
) -> None:
    before = {k: v.clone() for k, v in model.state_dict().items()}
    result = prune_without_finetuning(model, loaders, 0.75)

    assert torch.equal(result.model.embed.weight, before["embed.weight"])
    assert torch.equal(result.model.head.weight, before["head.weight"])
    after_orig = model.state_dict()
    assert after_orig.keys() == before.keys()
    assert all(torch.equal(after_orig[k], v) for k, v in before.items())


def test_attention_heads_and_forward_pass_stay_valid(
    model: nn.Module, loaders: dict[str, DataLoader], forda: TimeSeriesDataset
) -> None:
    x, _ = next(iter(loaders["test"]))
    result = prune_without_finetuning(model, loaders, 0.9)
    pruned = result.model.eval()

    for block in pruned.blocks:
        attn = block.attn
        assert attn.n_heads >= 1
        assert attn.q.out_features == attn.k.out_features == attn.v.out_features
        assert attn.q.out_features == attn.out.in_features
        assert attn.q.out_features % attn.n_heads == 0
        assert block.ff.fc1.out_features == block.ff.fc2.in_features
        assert block.ff.fc1.out_features >= 1

    with torch.no_grad():
        out = pruned(x)
    assert out.shape == (len(x), forda.n_classes)


def test_neurons_result_gives_valid_row(
    model: nn.Module, loaders: dict[str, DataLoader], checkpoint: Path
) -> None:
    result = neurons.prune(model, 0.5, loaders["train"], loaders["val"], finetune_epochs=1)
    test = train_mod.evaluate(result.model, loaders["test"], torch.device("cpu"))
    _, ckpt = load_checkpoint(checkpoint)

    validate_row(
        cpu_row(
            method="neurons",
            target_sparsity=0.5,
            seed=ckpt["seed"],
            actual_sparsity=result.actual_sparsity,
            nonzero_params=result.nonzero_params,
            precision=result.precision,
            batch_size=loaders["test"].batch_size,
            test_accuracy=test["acc"],
        )
    )
    assert result.nonzero_params < count_params(model, only_prunable=True)


def test_neurons_has_prune_method_signature() -> None:
    expected = list(inspect.signature(PruneMethod.__call__).parameters)[1:]
    assert list(inspect.signature(neurons.prune).parameters) == expected


@pytest.mark.parametrize(("sparsity", "epochs"), [(0.0, 0), (0.6, 0), (0.5, -1)])
def test_neurons_rejects_bad_args(model: nn.Module, sparsity: float, epochs: int) -> None:
    with pytest.raises(ValueError):
        neurons.prune(model, sparsity, None, None, epochs)


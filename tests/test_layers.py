"""Tests for method 5, whole-layer removal, in src/methods/layers.py.

    pytest tests/test_layers.py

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
from src.methods import layers
from src.models import ModelConfig, build_model, count_params, load_checkpoint
from tests.helpers import cpu_row


def prune_without_finetuning(
    model: nn.Module, loaders: dict[str, DataLoader], sparsity: float = 0.5
) -> PrunedResult:
    return layers.prune(model, sparsity, loaders["train"], loaders["val"], finetune_epochs=0)


@pytest.mark.parametrize(
    ("depth", "sparsity", "expected"),
    [
        (4, 0.5, 2),
        (4, 0.75, 3),
        (4, 0.9, 3),  # keep at least 1 block
        (6, 0.5, 3),
        (6, 0.75, 4),
        (6, 0.9, 5),
        (1, 0.5, 0),
    ],
)
def test_num_blocks_to_remove(depth: int, sparsity: float, expected: int) -> None:
    assert layers.num_blocks_to_remove(depth, sparsity) == expected


@pytest.mark.parametrize(
    ("sparsity", "expected_blocks", "expected_sparsity"),
    [
        (0.5, 2, 0.5),
        (0.75, 1, 0.75),
        (0.9, 1, 0.75),  # 4-block model keeps at least 1 block
    ],
)
def test_removes_expected_number_of_blocks_transformer(
    model: nn.Module,
    loaders: dict[str, DataLoader],
    sparsity: float,
    expected_blocks: int,
    expected_sparsity: float,
) -> None:
    result = prune_without_finetuning(model, loaders, sparsity)

    assert len(result.model.blocks) == expected_blocks
    assert result.actual_sparsity == pytest.approx(expected_sparsity, abs=1e-6)
    assert result.nonzero_params == count_nonzero_weights(result.model)
    assert result.precision == "fp32"


@pytest.mark.parametrize("sparsity", TARGET_SPARSITIES)
def test_removes_blocks_mlp(loaders: dict[str, DataLoader], sparsity: float) -> None:
    cfg = ModelConfig(kind="mlp", n_channels=1, length=512, n_classes=2, width=256, depth=4)
    mlp = build_model(cfg).eval()
    result = prune_without_finetuning(mlp, loaders, sparsity)

    expected_remaining = 4 - layers.num_blocks_to_remove(4, sparsity)
    assert len(result.model.blocks) == expected_remaining
    assert result.nonzero_params == count_nonzero_weights(result.model)
    assert torch.equal(result.model.embed.weight, mlp.embed.weight)
    assert torch.equal(result.model.head.weight, mlp.head.weight)


def test_input_model_is_not_changed(
    model: nn.Module, loaders: dict[str, DataLoader]
) -> None:
    orig_depth = len(model.blocks)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    prune_without_finetuning(model, loaders, 0.5)

    assert len(model.blocks) == orig_depth
    after = model.state_dict()
    assert after.keys() == before.keys()
    assert all(torch.equal(after[k], v) for k, v in before.items())


def test_layers_result_gives_valid_row(
    model: nn.Module, loaders: dict[str, DataLoader], checkpoint: Path
) -> None:
    result = layers.prune(model, 0.5, loaders["train"], loaders["val"], finetune_epochs=1)
    test = train_mod.evaluate(result.model, loaders["test"], torch.device("cpu"))
    _, ckpt = load_checkpoint(checkpoint)

    validate_row(
        cpu_row(
            method="layers",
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


def test_layers_has_prune_method_signature() -> None:
    expected = list(inspect.signature(PruneMethod.__call__).parameters)[1:]
    assert list(inspect.signature(layers.prune).parameters) == expected


@pytest.mark.parametrize(("sparsity", "epochs"), [(0.0, 0), (0.6, 0), (0.5, -1)])
def test_layers_rejects_bad_args(model: nn.Module, sparsity: float, epochs: int) -> None:
    with pytest.raises(ValueError):
        layers.prune(model, sparsity, None, None, epochs)


"""Tests for method 1, masking, in src/methods/masking.py.

    pytest tests/test_masking.py

Runs on the CPU with the fixtures from tests/conftest.py and at most one fine-tuning epoch.
"""

import inspect
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import src.train as train_mod
from src.data import TimeSeriesDataset, make_dataloaders
from src.interface import (
    TARGET_SPARSITIES,
    PrunedResult,
    PruneMethod,
    count_nonzero_weights,
    validate_row,
)
from src.methods import masking
from src.models import count_params, load_checkpoint, prunable_linears
from tests.helpers import cpu_row


@pytest.fixture
def loaders(forda: TimeSeriesDataset) -> dict[str, DataLoader]:
    return make_dataloaders(forda, batch_size=32)


def prune_without_finetuning(
    model: nn.Module, loaders: dict[str, DataLoader], sparsity: float = 0.75
) -> PrunedResult:
    return masking.prune(model, sparsity, loaders["train"], loaders["val"], finetune_epochs=0)


def masks(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: layer.weight_mask.clone() for name, layer in prunable_linears(model).items()}


def prunable_weight_names(model: nn.Module) -> set[str]:
    return {f"{name}.weight" for name in prunable_linears(model)}


@pytest.mark.parametrize("sparsity", TARGET_SPARSITIES)
def test_actual_sparsity_is_close_to_target(
    model: nn.Module, loaders: dict[str, DataLoader], sparsity: float
) -> None:
    result = prune_without_finetuning(model, loaders, sparsity)

    assert result.actual_sparsity == pytest.approx(sparsity, abs=1e-3)
    assert result.nonzero_params == count_nonzero_weights(result.model)
    assert result.precision == "fp32"


def test_masks_stay_in_the_forward_pass(model: nn.Module, loaders: dict[str, DataLoader]) -> None:
    masked = prune_without_finetuning(model, loaders).model

    for layer in prunable_linears(masked).values():
        assert hasattr(layer, "weight_orig") and hasattr(layer, "weight_mask")
    assert not hasattr(masked.embed, "weight_mask")
    assert not hasattr(masked.head, "weight_mask")


def test_pruning_changes_only_prunable_weights(
    model: nn.Module, loaders: dict[str, DataLoader]
) -> None:
    before = {k: v.clone() for k, v in model.state_dict().items()}
    after = masking.make_permanent(prune_without_finetuning(model, loaders).model).state_dict()

    assert after.keys() == before.keys()
    prunable = prunable_weight_names(model)
    for name, weight in before.items():
        if name in prunable:
            kept = after[name] != 0
            assert torch.equal(after[name][kept], weight[kept]), name
        else:
            assert torch.equal(after[name], weight), name  # embed, head, biases, norms


def test_input_model_is_not_changed(model: nn.Module, loaders: dict[str, DataLoader]) -> None:
    before = {k: v.clone() for k, v in model.state_dict().items()}
    prune_without_finetuning(model, loaders)
    after = model.state_dict()
    assert after.keys() == before.keys()
    assert all(torch.equal(after[k], v) for k, v in before.items())


def test_pruned_weights_stay_zero_after_finetuning(
    model: nn.Module, loaders: dict[str, DataLoader]
) -> None:
    masks_after_pruning = masks(prune_without_finetuning(model, loaders).model)

    result = masking.prune(model, 0.75, loaders["train"], loaders["val"], finetune_epochs=1)

    for name, layer in prunable_linears(result.model).items():
        assert torch.equal(layer.weight_mask, masks_after_pruning[name]), name
        assert not layer.weight[layer.weight_mask == 0].any(), name
    assert result.actual_sparsity == pytest.approx(0.75, abs=1e-3)


def test_training_step_keeps_masked_weights_zero(
    model: nn.Module, loaders: dict[str, DataLoader]
) -> None:
    masked = prune_without_finetuning(model, loaders).model
    orig_before = {n: layer.weight_orig.clone() for n, layer in prunable_linears(masked).items()}
    opt = torch.optim.AdamW(masked.parameters(), lr=1e-2)

    train_mod.train_epoch(masked, loaders["train"], opt, torch.device("cpu"))

    for name, layer in prunable_linears(masked).items():
        assert not torch.equal(layer.weight_orig, orig_before[name]), f"{name} was not trained"
        assert not layer.weight[layer.weight_mask == 0].any(), name


def test_permanent_copy_gives_same_predictions(
    model: nn.Module, loaders: dict[str, DataLoader], forda: TimeSeriesDataset
) -> None:
    x, _ = next(iter(loaders["test"]))
    masked = prune_without_finetuning(model, loaders).model.eval()
    plain = masking.make_permanent(masked).eval()

    with torch.no_grad():
        dense_out, masked_out, plain_out = model(x), masked(x), plain(x)

    assert masked_out.shape == dense_out.shape == (len(x), forda.n_classes)
    torch.testing.assert_close(plain_out, masked_out)
    for layer in prunable_linears(plain).values():
        assert type(layer) is nn.Linear and not hasattr(layer, "weight_mask")
    assert all(hasattr(layer, "weight_mask") for layer in prunable_linears(masked).values())
    assert count_nonzero_weights(plain) == count_nonzero_weights(masked)


def test_masking_result_gives_valid_row(
    model: nn.Module, loaders: dict[str, DataLoader], checkpoint: Path
) -> None:
    result = masking.prune(model, 0.9, loaders["train"], loaders["val"], finetune_epochs=1)
    test = train_mod.evaluate(result.model, loaders["test"], torch.device("cpu"))
    _, ckpt = load_checkpoint(checkpoint)

    validate_row(
        cpu_row(
            method="masking",
            target_sparsity=0.9,
            seed=ckpt["seed"],
            actual_sparsity=result.actual_sparsity,
            nonzero_params=result.nonzero_params,
            precision=result.precision,
            batch_size=loaders["test"].batch_size,
            test_accuracy=test["acc"],
        )
    )
    assert result.nonzero_params < count_params(model, only_prunable=True)


def test_masking_has_prune_method_signature() -> None:
    expected = list(inspect.signature(PruneMethod.__call__).parameters)[1:]  # without self
    assert list(inspect.signature(masking.prune).parameters) == expected


@pytest.mark.parametrize(("sparsity", "epochs"), [(0.0, 0), (0.6, 0), (0.5, -1)])
def test_masking_rejects_bad_args(model: nn.Module, sparsity: float, epochs: int) -> None:
    with pytest.raises(ValueError):
        masking.prune(model, sparsity, None, None, epochs)

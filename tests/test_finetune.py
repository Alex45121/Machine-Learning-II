"""Tests for the shared fine-tuning in src/finetune.py.

    pytest tests/test_finetune.py

Runs on the CPU with the fixtures from tests/conftest.py. The validation accuracies are
replaced by fixed values where a test needs to control which epoch is best.
"""

import copy
from collections.abc import Sequence

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import src.finetune as finetune_mod
from src.finetune import finetune


def fake_val_accuracies(monkeypatch: pytest.MonkeyPatch, accuracies: Sequence[float]) -> None:
    """Let the n-th validation in finetune() return accuracies[n]; epoch 0 comes first."""
    values = iter(accuracies)
    monkeypatch.setattr(finetune_mod, "evaluate", lambda *args: {"acc": next(values), "loss": 0.0})


def record_states_after_each_epoch(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Make finetune() store a copy of the weights after every training epoch."""
    states: list[dict] = []
    train_epoch = finetune_mod.train_epoch

    def train_and_record(model: nn.Module, *args: object) -> float:
        loss = train_epoch(model, *args)
        states.append(copy.deepcopy(model.state_dict()))
        return loss

    monkeypatch.setattr(finetune_mod, "train_epoch", train_and_record)
    return states


def same_weights(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return copy.deepcopy(model.state_dict())


def test_zero_epochs_leaves_model_unchanged(
    model: nn.Module, loaders: dict[str, DataLoader]
) -> None:
    before = snapshot(model)
    finetune(model, loaders["train"], loaders["val"], epochs=0)
    assert same_weights(model.state_dict(), before)


def test_trains_all_parameters(
    model: nn.Module, loaders: dict[str, DataLoader], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_val_accuracies(monkeypatch, [0.5, 0.9])
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    finetune(model, loaders["train"], loaders["val"], epochs=1)

    for name, param in model.named_parameters():
        assert not torch.equal(param, before[name]), f"{name} was not trained"


def test_keeps_best_epoch(
    model: nn.Module, loaders: dict[str, DataLoader], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_val_accuracies(monkeypatch, [0.5, 0.6, 0.8, 0.7])
    states = record_states_after_each_epoch(monkeypatch)

    finetune(model, loaders["train"], loaders["val"], epochs=3)

    assert len(states) == 3
    assert same_weights(model.state_dict(), states[1])


def test_keeps_epoch_0_without_improvement(
    model: nn.Module, loaders: dict[str, DataLoader], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_val_accuracies(monkeypatch, [0.7, 0.6, 0.7])
    before = snapshot(model)

    finetune(model, loaders["train"], loaders["val"], epochs=2)

    assert same_weights(model.state_dict(), before)

"""Fixtures shared by the tests of the interface, the fine-tuning and the pruning methods.

Uses checkpoints/FordA_transformer_seed<k>.pt when it exists; otherwise a model is trained
in quick mode on the CPU first (a few seconds, FordA is downloaded if it is not in data/).
"""

import shutil
from pathlib import Path

import pytest
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data import TimeSeriesDataset, load_dataset, make_dataloaders, quick_subset
from src.interface import checkpoint_name, checkpoint_paths
from src.models import load_checkpoint
from tests.helpers import train_quick


@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    paths = checkpoint_paths("FordA", "transformer")
    if paths:
        return paths[min(paths)]
    return train_quick(tmp_path_factory.mktemp("quick_run"))


@pytest.fixture(scope="session")
def forda(checkpoint: Path) -> TimeSeriesDataset:
    _, ckpt = load_checkpoint(checkpoint)
    ds = load_dataset("FordA", pad_to_multiple=ckpt["config"]["patch_len"])
    return quick_subset(ds, n_per_split=64, seed=0)


@pytest.fixture
def model(checkpoint: Path) -> nn.Module:
    model, _ = load_checkpoint(checkpoint)
    return model.eval()


@pytest.fixture
def loaders(forda: TimeSeriesDataset) -> dict[str, DataLoader]:
    return make_dataloaders(forda, batch_size=32)


@pytest.fixture
def checkpoint_dir(checkpoint: Path, tmp_path: Path) -> Path:
    """A checkpoint folder with only the FordA Transformer of seed 0."""
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    shutil.copy(checkpoint, folder / checkpoint_name("FordA", "transformer", 0))
    return folder

"""Tests for src/models.py and src/train.py. Fast ones run on CPU: pytest -m "not slow"."""

import json
import os

import numpy as np
import pytest
import torch

import src.train as train_mod
from src.data import TimeSeriesDataset
from src.models import (
    ModelConfig,
    build_model,
    count_params,
    load_checkpoint,
    prunable_linears,
    save_checkpoint,
)

# (channels, length padded to a multiple of 16, classes) for the four project datasets
SHAPES = {
    "FordA": (1, 512, 2),
    "ElectricDevices": (1, 96, 7),
    "StarLightCurves": (1, 1024, 3),
    "FaceDetection": (144, 64, 2),
}


def make_cfg(kind, name="FordA", **kw):
    c, length, k = SHAPES[name]
    return ModelConfig(kind=kind, n_channels=c, length=length, n_classes=k, **kw)


@pytest.mark.parametrize("kind", ["transformer", "mlp"])
@pytest.mark.parametrize("name", list(SHAPES))
def test_forward_shape(kind, name):
    cfg = make_cfg(kind, name)
    model = build_model(cfg).eval()
    x = torch.randn(3, cfg.n_channels, cfg.length)
    assert model(x).shape == (3, cfg.n_classes)


@pytest.mark.parametrize("kind", ["transformer", "mlp"])
@pytest.mark.parametrize("width", [128, 256])
def test_prunable_layers_are_multiples_of_64(kind, width):
    model = build_model(make_cfg(kind, width=width))
    layers = prunable_linears(model)
    assert layers, "no prunable layers found"
    for name, lin in layers.items():
        assert lin.in_features % 64 == 0 and lin.out_features % 64 == 0, name
    assert not any(n.startswith("embed") or n.startswith("head") for n in layers)


def test_prunable_layer_names_transformer():
    names = set(prunable_linears(build_model(make_cfg("transformer", depth=2))))
    for i in range(2):
        for part in ["attn.q", "attn.k", "attn.v", "attn.out", "ff.fc1", "ff.fc2"]:
            assert f"blocks.{i}.{part}" in names


@pytest.mark.parametrize("kind", ["transformer", "mlp"])
def test_layer_removal_keeps_shapes(kind):
    cfg = make_cfg(kind, depth=4)
    model = build_model(cfg).eval()
    del model.blocks[1]
    del model.blocks[-1]
    assert len(model.blocks) == 2
    assert model(torch.randn(2, cfg.n_channels, cfg.length)).shape == (2, cfg.n_classes)


def test_fewer_heads_after_pruning_still_runs():
    # Neuron removal may cut whole heads: shrink q/k/v/out by one head and lower n_heads.
    cfg = make_cfg("transformer", width=128, n_heads=4)
    model = build_model(cfg).eval()
    attn = model.blocks[0].attn
    keep = 96  # 3 heads of 32
    for name in ["q", "k", "v"]:
        old = getattr(attn, name)
        new = torch.nn.Linear(old.in_features, keep)
        new.weight.data, new.bias.data = old.weight.data[:keep].clone(), old.bias.data[:keep].clone()
        setattr(attn, name, new)
    old = attn.out
    new = torch.nn.Linear(keep, old.out_features)
    new.weight.data, new.bias.data = old.weight.data[:, :keep].clone(), old.bias.data.clone()
    attn.out = new
    attn.n_heads = 3
    assert model(torch.randn(2, cfg.n_channels, cfg.length)).shape == (2, cfg.n_classes)


def test_bad_config_is_rejected():
    with pytest.raises(ValueError):
        ModelConfig(kind="transformer", n_channels=1, length=500, n_classes=2, patch_len=16)
    with pytest.raises(ValueError):
        ModelConfig(kind="cnn", n_channels=1, length=512, n_classes=2)


@pytest.mark.parametrize("kind", ["transformer", "mlp"])
def test_checkpoint_round_trip(kind, tmp_path):
    cfg = make_cfg(kind)
    model = build_model(cfg).eval()
    path = save_checkpoint(tmp_path / "m.pt", model, seed=3)
    loaded, ckpt = load_checkpoint(path)
    loaded.eval()
    x = torch.randn(2, cfg.n_channels, cfg.length)
    assert torch.equal(model(x), loaded(x))
    assert ckpt["seed"] == 3
    assert count_params(loaded) == count_params(model)


def fake_dataset(n=40, c=1, length=64, k=2, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, size=3 * n)
    X = rng.standard_normal((3 * n, c, length)).astype(np.float32)
    X[:, :, : length // 2] += y[:, None, None]  # learnable signal
    return TimeSeriesDataset(
        name="Fake",
        X_train=X[:n], y_train=y[:n],
        X_val=X[n : 2 * n], y_val=y[n : 2 * n],
        X_test=X[2 * n :], y_test=y[2 * n :],
        class_names=[str(i) for i in range(k)],
        orig_length=length,
        mean=np.zeros(c, dtype=np.float32),
        std=np.ones(c, dtype=np.float32),
    )


@pytest.mark.parametrize("kind", ["transformer", "mlp"])
def test_quick_training_writes_outputs(kind, tmp_path, monkeypatch):
    monkeypatch.setattr(train_mod, "load_dataset", lambda *a, **kw: fake_dataset())
    args = train_mod.parse_args([
        "--model", kind, "--quick", "--device", "cpu",
        "--checkpoint-dir", str(tmp_path / "ckpt"),
        "--results-dir", str(tmp_path / "res"),
    ])
    result = train_mod.train(args)
    out = json.loads((tmp_path / "res" / f"FordA_{kind}_seed0_quick.json").read_text())
    assert out["epochs_run"] == 2
    assert 0.0 <= out["test_acc"] <= 1.0
    assert (tmp_path / "ckpt" / f"FordA_{kind}_seed0_quick.pt").exists()
    assert result["n_params_prunable"] < result["n_params"]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="2:4 sparsity needs a CUDA GPU with compute capability 8.0+",
)
@pytest.mark.skipif(
    os.name == "nt", reason="2:4 does not run in native Windows PyTorch; run it in WSL2"
)
def test_prunable_layers_accept_2to4():
    from torch.sparse import SparseSemiStructuredTensor, to_sparse_semi_structured

    SparseSemiStructuredTensor._FORCE_CUTLASS = True
    model = build_model(make_cfg("transformer")).half().cuda().eval()
    for lin in prunable_linears(model).values():
        w = lin.weight.detach()
        groups = w.reshape(-1, 4)
        keep = groups.abs().topk(2, dim=1).indices
        mask = torch.zeros_like(groups, dtype=torch.bool).scatter_(1, keep, True).reshape(w.shape)
        lin.weight = torch.nn.Parameter(to_sparse_semi_structured(w * mask))
    x = torch.randn(4, 1, 512, device="cuda", dtype=torch.half)
    assert model(x).shape == (4, 2)


def test_lr_warmup_then_cosine():
    f = train_mod.lr_factor(epochs=100, warmup=5)
    assert [round(f(e), 2) for e in range(5)] == [0.2, 0.4, 0.6, 0.8, 1.0]
    assert f(5) == pytest.approx(1.0)
    assert f(99) < 0.01
    assert all(f(e) >= f(e + 1) for e in range(5, 99))  # only goes down after warmup


def test_run_name_and_train_args_in_json(tmp_path, monkeypatch):
    monkeypatch.setattr(train_mod, "load_dataset", lambda *a, **kw: fake_dataset())
    args = train_mod.parse_args([
        "--quick", "--device", "cpu", "--name", "custom", "--lr", "3e-4",
        "--checkpoint-dir", str(tmp_path / "ckpt"), "--results-dir", str(tmp_path / "res"),
    ])
    train_mod.train(args)
    out = json.loads((tmp_path / "res" / "custom_quick.json").read_text())
    assert out["train_args"]["lr"] == 3e-4
    assert out["train_args"]["warmup_epochs"] == 5


def test_sweep_runs_grid_and_resumes(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "scripts" / "sweep_baseline.py"
    spec = importlib.util.spec_from_file_location("sweep_baseline", path)
    sweep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep)
    monkeypatch.setattr(train_mod, "load_dataset", lambda *a, **kw: fake_dataset())
    argv = [
        "--quick", "--device", "cpu", "--lrs", "1e-3", "3e-4", "--patch-lens", "8", "--dropouts", "0.1",
        "--results-dir", str(tmp_path / "res"), "--checkpoint-dir", str(tmp_path / "ckpt"),
    ]
    rows = sweep.main(argv)
    assert len(rows) == 2
    summary = (tmp_path / "res" / "FordA_transformer_summary_quick.md").read_text()
    assert summary.count("\n| ") == 3  # header + 2 runs (separator line starts with "|---")
    called = []
    monkeypatch.setattr(sweep, "train", lambda *a, **kw: called.append(1))
    assert len(sweep.main(argv)) == 2 and not called  # second call reuses the JSON files

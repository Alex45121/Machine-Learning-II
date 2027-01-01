"""Tests for src/measure.py. All run on the CPU; the GPU tests skip without CUDA."""

import os
import sys
import time
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.utils.prune as torch_prune

import src.measure as measure_mod
from src.measure import MEASURE_COLUMNS, count_flops, count_linear_flops, measure
from src.models import ModelConfig, build_model

FORDA = dict(n_channels=1, length=512, n_classes=2)


def transformer(**kw) -> nn.Module:
    return build_model(ModelConfig(kind="transformer", **FORDA, **kw)).eval()


def transformer_flops(n=32, d=128, depth=4, patch=16, ff=512, heads_width=None) -> int:
    """FordA Transformer FLOPs per sample, worked out by hand."""
    dq = heads_width or d
    embed = 2 * n * patch * d
    qkv = 3 * 2 * n * d * dq
    out = 2 * n * dq * d
    attention = 2 * (2 * n * n * dq)
    feed_forward = 2 * (2 * n * d * ff)
    head = 2 * d * 2
    return embed + depth * (qkv + out + attention + feed_forward) + head


def test_measure_returns_the_measure_columns_on_cpu() -> None:
    model = nn.Sequential(nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 2))
    measured = measure(model, torch.randn(5, 8), torch.device("cpu"))

    assert tuple(measured) == MEASURE_COLUMNS
    assert measured["latency_ms_median"] > 0 and measured["latency_ms_iqr"] >= 0
    assert measured["peak_memory_mb"] > 0
    assert measured["energy_j_per_inference"] is None
    assert measured["gpu_clock_mhz"] is None and measured["gpu_temp_c"] is None


def test_flops_count_nonzero_weights_and_rows() -> None:
    layer = nn.Linear(4, 3)
    with torch.no_grad():
        layer.weight[0] = 0  # 8 of 12 weights left
    x = torch.randn(1, 5, 4)  # one sample of 5 rows, like 5 patches

    assert count_linear_flops(layer, x) == 2 * 5 * 8


def test_transformer_flops_match_the_hand_count() -> None:
    x = torch.randn(1, 1, 512)
    assert count_flops(transformer(), x) == transformer_flops()


def test_mlp_flops_match_the_hand_count() -> None:
    model = build_model(ModelConfig(kind="mlp", width=256, **FORDA)).eval()
    expected = 2 * 512 * 256 + 4 * (2 * 256 * 256) + 2 * 256 * 2
    assert count_flops(model, torch.randn(1, 1, 512)) == expected


def test_flops_are_per_sample_when_given_one_sample_of_a_batch() -> None:
    model, x = transformer(), torch.randn(8, 1, 512)
    assert count_flops(model, x[:1]) * 8 == count_flops(model, x)


def test_masked_layers_count_only_kept_weights() -> None:
    model = transformer()
    dense = count_flops(model, torch.randn(1, 1, 512))
    fc1 = model.blocks[0].ff.fc1
    torch_prune.l1_unstructured(fc1, "weight", amount=0.5)  # like the masking method

    removed = 2 * 32 * (fc1.weight.numel() // 2)
    assert count_flops(model, torch.randn(1, 1, 512)) == dense - removed


def test_removed_block_and_pruned_heads_are_counted() -> None:
    model = transformer()
    del model.blocks[3]
    one_less = transformer_flops(depth=3)
    assert count_flops(model, torch.randn(1, 1, 512)) == one_less

    # Cut every block from 4 heads to 3 (q, k, v 128 -> 96 outputs), as removing heads does.
    model = transformer()
    for block in model.blocks:
        attn = block.attn
        for name in ["q", "k", "v"]:
            setattr(attn, name, nn.Linear(128, 96))
        attn.out = nn.Linear(96, 128)
        attn.n_heads = 3
    assert count_flops(model, torch.randn(1, 1, 512)) == transformer_flops(heads_width=96)


def test_snack_like_layers_are_counted_by_their_values() -> None:
    class Snack(nn.Module):  # stand-in with the attribute the real SNACK layer has
        def __init__(self) -> None:
            super().__init__()
            self.values = nn.Parameter(torch.tensor([1.0, 0.0, 2.0, 3.0]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x[..., :2]

    assert count_flops(Snack(), torch.randn(1, 5, 8)) == 2 * 5 * 3


def test_timing_stops_at_the_budget_on_slow_models(monkeypatch) -> None:
    class Slow(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            time.sleep(0.02)
            return x

    monkeypatch.setitem(measure_mod.TIME_BUDGET_SECONDS, "cpu", 0.05)
    forward = measure_mod._forward_fn(Slow(), torch.randn(1, 4), torch.device("cpu"))
    times = measure_mod._timed_calls(forward, 0.05)

    assert len(times) == measure_mod.MIN_TIMED_CALLS
    assert all(t >= 15 for t in times)


def test_warm_up_needs_both_the_calls_and_the_time(monkeypatch) -> None:
    monkeypatch.setattr(measure_mod, "WARMUP_CALLS", 5)
    fast = measure_mod._warm_up(lambda: 0.0, min_seconds=0.05)
    assert fast > 5  # 5 instant calls are not enough: it keeps going until 0.05 s

    def slow() -> float:
        time.sleep(0.02)
        return 20.0

    monkeypatch.setattr(measure_mod, "WARMUP_CALLS", 50)
    monkeypatch.setattr(measure_mod, "WARMUP_MAX_SECONDS", 0.05)
    assert measure_mod._warm_up(slow, min_seconds=1.0) == 5  # capped, after the minimum 5


def fake_pynvml(counter_steps: list[int]) -> types.ModuleType:
    """A pynvml stand-in whose energy counter returns `counter_steps` one read at a time."""
    reads = iter(counter_steps)
    last = [counter_steps[0]]

    def energy(_handle) -> int:
        last[0] = next(reads, last[0])
        return last[0]

    return types.SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda i: i,
        nvmlDeviceGetTotalEnergyConsumption=energy,
        nvmlDeviceGetClockInfo=lambda h, kind: 1500,
        nvmlDeviceGetTemperature=lambda h, kind: 60,
        NVML_CLOCK_SM=0,
        NVML_TEMPERATURE_GPU=0,
    )


def test_energy_loop_waits_until_the_counter_moves(monkeypatch) -> None:
    # Start at 1000 mJ; the counter stays still on the first two reads after the
    # minimum time, then moves by 500 mJ.
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml([1000, 1000, 1000, 1500]))
    monkeypatch.setattr(measure_mod, "ENERGY_SECONDS", 0.02)
    monkeypatch.setattr(measure_mod, "SAMPLE_EVERY_SECONDS", 0.0)
    calls = []

    def forward() -> float:
        calls.append(1)
        time.sleep(0.01)
        return 10.0

    joules, clock, temp = measure_mod._energy_clock_temp(forward, lambda: None, 0, 4)

    assert joules == pytest.approx(0.5 / (len(calls) * 4))
    assert clock == 1500 and temp == 60


def test_energy_loop_gives_up_with_a_clear_error(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml([1000]))
    monkeypatch.setattr(measure_mod, "ENERGY_SECONDS", 0.01)
    monkeypatch.setattr(measure_mod, "ENERGY_MAX_SECONDS", 0.03)

    with pytest.raises(RuntimeError, match="energy counter did not change"):
        measure_mod._energy_clock_temp(lambda: 1.0, lambda: None, 0, 1)


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@needs_cuda
def test_measure_on_the_gpu_fills_every_column() -> None:
    device = torch.device("cuda")
    model = transformer().to(device)
    measured = measure(model, torch.randn(32, 1, 512, device=device), device)

    assert all(measured[c] is not None for c in MEASURE_COLUMNS)
    assert measured["energy_j_per_inference"] > 0
    assert measured["gpu_clock_mhz"] > 0


@needs_cuda
@pytest.mark.skipif(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8,
    reason="2:4 sparsity needs compute capability 8.0+",
)
@pytest.mark.skipif(
    os.name == "nt", reason="2:4 does not run in native Windows PyTorch; run it in WSL2"
)
def test_2to4_layers_count_half_their_weights() -> None:
    from torch.sparse import SparseSemiStructuredTensor, to_sparse_semi_structured

    SparseSemiStructuredTensor._FORCE_CUTLASS = True
    layer = nn.Linear(128, 128).half().cuda()
    w = layer.weight.detach()
    groups = w.reshape(-1, 4)
    keep = groups.abs().topk(2, dim=1).indices
    mask = torch.zeros_like(groups, dtype=torch.bool).scatter_(1, keep, True).reshape(w.shape)
    layer.weight = nn.Parameter(to_sparse_semi_structured(w * mask))
    x = torch.randn(1, 32, 128, device="cuda", dtype=torch.half)

    assert count_flops(layer, x) == 2 * 32 * (128 * 128 // 2)

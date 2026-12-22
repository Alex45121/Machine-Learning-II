"""Measure one pruned model at one batch size: the measurement columns of a result row.

    from src.measure import measure
    row.update(measure(model, x, device))

This is a stub until the benchmark script (task 5) replaces `measure`; keep its signature
and return keys so src/run.py does not change. What the stub does:

- latency: median and IQR of WARMUP + REPEATS forward passes, timed with perf_counter.
- energy, GPU clock, GPU temperature: read from NVML on CUDA; empty (None) on the CPU.
- peak memory: torch.cuda.max_memory_allocated on CUDA. On the CPU it is only the size
  of the parameters and buffers, a stand-in, not a measurement.
- FLOPs: 2 x non-zero weights x rows, summed over the nn.Linear layers, for one sample.
  Attention matmuls and layers that are not nn.Linear (e.g. SNACK) are not counted.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

WARMUP = 3
REPEATS = 10
MB = 2**20
MEASURE_COLUMNS: tuple[str, ...] = (
    "latency_ms_median",
    "latency_ms_iqr",
    "energy_j_per_inference",
    "peak_memory_mb",
    "flops",
    "gpu_clock_mhz",
    "gpu_temp_c",
)


def measure(model: nn.Module, x: torch.Tensor, device: torch.device) -> dict[str, object]:
    """The MEASURE_COLUMNS for `model` on the batch `x` (already on `device`, right dtype)."""
    model.eval()
    on_gpu = device.type == "cuda"
    nvml = _nvml_handle(device) if on_gpu else None
    if on_gpu:
        torch.cuda.reset_peak_memory_stats(device)
    energy_start = _energy_mj(nvml)
    times_ms = _forward_times_ms(model, x, device)
    energy_end = _energy_mj(nvml)

    q1, median, q3 = np.percentile(times_ms, [25, 50, 75])
    clock_mhz, temp_c = _clock_and_temp(nvml)
    return {
        "latency_ms_median": float(median),
        "latency_ms_iqr": float(q3 - q1),
        "energy_j_per_inference": _energy_per_sample(energy_start, energy_end, len(x)),
        "peak_memory_mb": _peak_memory_mb(model, device),
        "flops": count_linear_flops(model, x[:1]),
        "gpu_clock_mhz": clock_mhz,
        "gpu_temp_c": temp_c,
    }


@torch.no_grad()
def _forward_times_ms(model: nn.Module, x: torch.Tensor, device: torch.device) -> list[float]:
    times = []
    for i in range(WARMUP + REPEATS):
        start = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if i >= WARMUP:
            times.append((time.perf_counter() - start) * 1000)
    return times


@torch.no_grad()
def count_linear_flops(model: nn.Module, x: torch.Tensor) -> int:
    """2 x non-zero weights x rows of every nn.Linear call in one forward pass of `x`."""
    flops = 0

    def count(layer: nn.Linear, inputs: tuple[torch.Tensor, ...], _output: torch.Tensor) -> None:
        nonlocal flops
        rows = inputs[0].numel() // layer.in_features
        flops += 2 * rows * int(torch.count_nonzero(layer.weight))

    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    hooks = [layer.register_forward_hook(count) for layer in linears]
    try:
        model(x)
    finally:
        for hook in hooks:
            hook.remove()
    return flops


def _peak_memory_mb(model: nn.Module, device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / MB
    tensors = [*model.parameters(), *model.buffers()]
    return sum(t.numel() * t.element_size() for t in tensors) / MB


def _nvml_handle(device: torch.device):
    import pynvml

    pynvml.nvmlInit()
    return pynvml.nvmlDeviceGetHandleByIndex(device.index or 0)


def _energy_mj(handle) -> int | None:
    if handle is None:
        return None
    import pynvml

    return pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)


def _energy_per_sample(start_mj: int | None, end_mj: int | None, batch_size: int) -> float | None:
    if start_mj is None or end_mj is None:
        return None
    # The counter also covers the warmup passes. It only ticks every few ms, so very fast
    # runs can read 0, which validate_row rejects: that row then needs the real benchmark.
    return (end_mj - start_mj) / 1000 / ((WARMUP + REPEATS) * batch_size)


def _clock_and_temp(handle) -> tuple[float | None, float | None]:
    if handle is None:
        return None, None
    import pynvml

    clock = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
    temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
    return float(clock), float(temp)

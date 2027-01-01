"""Measure one pruned model at one batch size: the measurement columns of a result row.

    from src.measure import measure
    row.update(measure(model, x, device))

    python -m src.measure checkpoints/FordA_transformer_seed0.pt      # try it on one checkpoint

`src/run.py` calls `measure` once per row. The function keeps the signature and return
keys of the stub it replaced (task 5), so the run script did not change.

How each column is measured (the reasons are in docs/benchmark.md):

- latency: one forward pass at a time, each timed with CUDA events (perf_counter on the
  CPU) and synchronised, so a number is the time from calling the model to having the
  output. Warm-up first (at least 50 calls and 1 s on the GPU, so the clock has ramped
  up), then up to TIMED_CALLS timed calls within a time budget.
  Median and IQR (Q3 - Q1) in ms per batch.
- energy: a separate loop of forward passes that lasts at least ENERGY_SECONDS, read from
  the NVML energy counter, in joules per sample. Total board energy, idle power included.
- GPU clock and temperature: sampled during the energy loop (the GPU is under load then),
  median of the samples.
- peak memory: torch.cuda.max_memory_allocated during the timed calls (weights plus
  activations). On the CPU only the size of the parameters and buffers, a stand-in.
- FLOPs: multiply-adds x 2 of one sample, counted from the shapes seen in a real forward
  pass: every nn.Linear and SNACK layer with its non-zero weights only, plus the two
  attention matmuls (Q K^T and A V). Element-wise work (softmax, GELU, norms) is left out.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable

import numpy as np
import torch
import torch.nn as nn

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

# Latency. A call stops the timing loop when TIMED_CALLS are done, or when the budget is
# used up and at least MIN_TIMED_CALLS are done, so slow CPU runs (quick mode) stay short.
# Warm-up runs until both WARMUP_CALLS and WARMUP_SECONDS are reached (the GPU clock needs
# about a second under load to ramp up), but never longer than WARMUP_MAX_SECONDS.
WARMUP_CALLS = 50
WARMUP_SECONDS = {"cuda": 1.0, "cpu": 0.2}
WARMUP_MAX_SECONDS = 5.0
TIMED_CALLS = 200
MIN_TIMED_CALLS = 10
TIME_BUDGET_SECONDS = {"cuda": 5.0, "cpu": 1.0}

# Energy. The NVML counter only updates every few ms, so a short loop can read 0 J.
ENERGY_SECONDS = 1.0
ENERGY_MAX_SECONDS = 5.0
SAMPLE_EVERY_SECONDS = 0.1


def measure(model: nn.Module, x: torch.Tensor, device: torch.device) -> dict[str, object]:
    """The MEASURE_COLUMNS for `model` on the batch `x` (already on `device`, right dtype)."""
    model.eval()
    on_gpu = device.type == "cuda"
    with torch.no_grad():
        forward = _forward_fn(model, x, device)
        _warm_up(forward, WARMUP_SECONDS[device.type])
        if on_gpu:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        times_ms = _timed_calls(forward, TIME_BUDGET_SECONDS[device.type])
        peak_mb = _peak_memory_mb(model, device)
        energy, clock_mhz, temp_c = (None, None, None)
        if on_gpu:
            energy, clock_mhz, temp_c = _energy_clock_temp(
                forward, lambda: torch.cuda.synchronize(device), device.index or 0, len(x)
            )
        flops = count_flops(model, x[:1])

    q1, median, q3 = np.percentile(times_ms, [25, 50, 75])
    return {
        "latency_ms_median": float(median),
        "latency_ms_iqr": float(q3 - q1),
        "energy_j_per_inference": energy,
        "peak_memory_mb": peak_mb,
        "flops": flops,
        "gpu_clock_mhz": clock_mhz,
        "gpu_temp_c": temp_c,
    }


# --------------------------------------------------------------------------- latency


def _forward_fn(model: nn.Module, x: torch.Tensor, device: torch.device) -> Callable[[], float]:
    """One synchronised forward pass; returns its time in ms."""
    if device.type == "cuda":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        def forward() -> float:
            start.record()
            model(x)
            end.record()
            end.synchronize()
            return start.elapsed_time(end)

        return forward

    def forward_cpu() -> float:
        t0 = time.perf_counter()
        model(x)
        return (time.perf_counter() - t0) * 1000

    return forward_cpu


def _warm_up(forward: Callable[[], float], min_seconds: float) -> int:
    """Run until WARMUP_CALLS calls and `min_seconds` are both reached. Returns the calls.

    A slow model stops after WARMUP_MAX_SECONDS, once it has done at least 5 calls.
    """
    calls, t0 = 0, time.perf_counter()
    while True:
        forward()
        calls += 1
        elapsed = time.perf_counter() - t0
        if calls >= WARMUP_CALLS and elapsed >= min_seconds:
            return calls
        if calls >= 5 and elapsed >= WARMUP_MAX_SECONDS:
            return calls


def _timed_calls(forward: Callable[[], float], budget_s: float) -> list[float]:
    times, t0 = [], time.perf_counter()
    while len(times) < TIMED_CALLS:
        times.append(forward())
        if len(times) >= MIN_TIMED_CALLS and time.perf_counter() - t0 > budget_s:
            break
    return times


# --------------------------------------------------------------------------- memory


def _peak_memory_mb(model: nn.Module, device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / MB
    tensors = [*model.parameters(), *model.buffers()]
    return sum(t.numel() * t.element_size() for t in tensors) / MB


# --------------------------------------------------------------------------- energy


def _energy_clock_temp(
    forward: Callable[[], float], sync: Callable[[], None], gpu_index: int, batch_size: int
) -> tuple[float, float, float]:
    """Joules per sample, and the median SM clock (MHz) and temperature (C) under load."""
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
    calls, clocks, temps = 0, [], []
    sync()
    energy_start = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)  # mJ
    t0 = last_sample = time.perf_counter()
    while True:
        forward()
        calls += 1
        now = time.perf_counter()
        if now - last_sample >= SAMPLE_EVERY_SECONDS:
            clocks.append(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
            temps.append(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
            last_sample = now
        if now - t0 >= ENERGY_SECONDS:
            used_mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle) - energy_start
            if used_mj > 0 or now - t0 >= ENERGY_MAX_SECONDS:
                break
    if used_mj <= 0:
        raise RuntimeError(
            f"The NVML energy counter did not change in {ENERGY_MAX_SECONDS} s of forward "
            "passes, so the energy can't be measured on this GPU."
        )
    if not clocks:  # a single call took longer than the loop
        clocks.append(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
        temps.append(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
    return (
        used_mj / 1000 / (calls * batch_size),
        float(np.median(clocks)),
        float(np.median(temps)),
    )


# --------------------------------------------------------------------------- FLOPs


def _nonzero(t: torch.Tensor) -> int:
    """Non-zero entries of a weight. A 2:4 weight is compressed, so count its dense form."""
    try:
        return int(torch.count_nonzero(t))
    except (NotImplementedError, RuntimeError, TypeError):
        return int(torch.count_nonzero(t.to_dense()))


def _is_snack(module: nn.Module) -> bool:
    # By name, so this file never imports SNACK (it needs a GPU and a compiled extension).
    return type(module).__name__ == "Snack" and hasattr(module, "values")


@torch.no_grad()
def count_flops(model: nn.Module, x: torch.Tensor) -> int:
    """FLOPs (2 x multiply-adds) of one forward pass of `x`, from the shapes it really has.

    - nn.Linear (dense, masked or 2:4) and SNACK layers: 2 x rows x non-zero weights,
      where rows is the number of vectors the layer sees (e.g. 32 patches for one sample).
    - attention: Q K^T and A V, each 2 x n x n x d per sample, with d the width of q.
      Taken from the q output, so pruned heads and removed blocks are counted correctly.
    """
    flops = 0
    hooks = []

    def weight_layer(nonzero: int) -> Callable:
        def hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...], _output) -> None:
            nonlocal flops
            rows = inputs[0].numel() // inputs[0].shape[-1]
            flops += 2 * rows * nonzero

        return hook

    tokens: list[tuple[int, int]] = []  # (batch, n) of the attention call that is running

    def attention_input(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        b, n = inputs[0].shape[:2]
        tokens.append((b, n))

    def attention(_module: nn.Module, _inputs, q: torch.Tensor) -> None:
        nonlocal flops
        b, n = tokens[-1]
        d = q.shape[-1]  # width of q: heads x head_dim, after any pruning of heads
        flops += 2 * (2 * b * n * n * d)

    for module in model.modules():
        if isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(weight_layer(_nonzero(module.weight))))
        elif _is_snack(module):
            hooks.append(module.register_forward_hook(weight_layer(_nonzero(module.values))))
        if type(module).__name__ == "Attention" and hasattr(module, "q"):
            hooks.append(module.register_forward_pre_hook(attention_input))
            hooks.append(module.q.register_forward_hook(attention))
    try:
        model(x)
    finally:
        for hook in hooks:
            hook.remove()
    return flops


count_linear_flops = count_flops  # the stub's name, kept for older imports


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    from src.data import load_dataset
    from src.models import load_checkpoint
    from src.train import pick_device

    p = argparse.ArgumentParser(description="Measure one checkpoint at a few batch sizes.")
    p.add_argument("checkpoint")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32, 256])
    p.add_argument("--device", default="auto")
    p.add_argument("--fp16", action="store_true", help="cast model and inputs to fp16")
    args = p.parse_args(argv)

    device = pick_device(args.device)
    model, ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
    dtype = torch.float16 if args.fp16 else torch.float32
    model.to(device, dtype)
    ds = load_dataset(ckpt["dataset"], pad_to_multiple=ckpt["config"]["patch_len"])
    print(f"{args.checkpoint} on {device} ({dtype})")
    for bs in args.batch_sizes:
        index = np.arange(bs) % len(ds.X_test)
        x = torch.from_numpy(ds.X_test[index]).to(device, dtype)
        m = measure(model, x, device)
        print(
            f"batch {bs:4d}: {m['latency_ms_median']:.3f} ms (IQR {m['latency_ms_iqr']:.3f}), "
            f"energy {m['energy_j_per_inference']} J/sample, peak {m['peak_memory_mb']:.1f} MB, "
            f"{m['flops'] / 1e6:.1f} MFLOPs/sample, clock {m['gpu_clock_mhz']} MHz, "
            f"temp {m['gpu_temp_c']} C"
        )


if __name__ == "__main__":
    main()

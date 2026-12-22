"""Shared helpers for the tests of the interface and the pruning methods."""

import csv
from pathlib import Path

import src.train as train_mod
from src.interface import GPU_ONLY_COLUMNS


def train_quick(out_dir: Path, seed: int = 0) -> Path:
    """Train a FordA Transformer in quick mode on the CPU; returns the checkpoint path."""
    dirs = ["--checkpoint-dir", str(out_dir), "--results-dir", str(out_dir)]
    args = train_mod.parse_args(["--quick", "--device", "cpu", "--seed", str(seed), *dirs])
    return Path(train_mod.train(args)["checkpoint"])


def make_row(**overrides: object) -> dict[str, object]:
    """A valid GPU result row; keyword arguments replace single values."""
    row: dict[str, object] = {
        "dataset": "FordA",
        "model": "transformer",
        "method": "no_pruning",
        "target_sparsity": 0.0,
        "actual_sparsity": 0.0,
        "seed": 0,
        "precision": "fp32",
        "device": "cuda",
        "batch_size": 32,
        "test_accuracy": 0.9,
        "latency_ms_median": 1.2,
        "latency_ms_iqr": 0.1,
        "energy_j_per_inference": 0.01,
        "peak_memory_mb": 50.0,
        "flops": 1_000_000,
        "nonzero_params": 786_432,
        "gpu_clock_mhz": 1800.0,
        "gpu_temp_c": 60.0,
        "timestamp": "2026-12-17T14:03:00",
        "git_commit": "1ef0e85",
    }
    return row | overrides


def cpu_row(**overrides: object) -> dict[str, object]:
    """A valid CPU result row, with the GPU-only columns left empty."""
    return make_row(device="cpu", **dict.fromkeys(GPU_ONLY_COLUMNS), **overrides)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

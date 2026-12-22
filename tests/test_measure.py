"""Tests for the measuring stub in src/measure.py (CPU)."""

import torch
import torch.nn as nn

from src.measure import MEASURE_COLUMNS, count_linear_flops, measure


def test_measure_returns_the_measure_columns_on_cpu() -> None:
    model = nn.Sequential(nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 2))
    measured = measure(model, torch.randn(5, 8), torch.device("cpu"))

    assert tuple(measured) == MEASURE_COLUMNS
    assert measured["latency_ms_median"] > 0 and measured["peak_memory_mb"] > 0
    assert measured["energy_j_per_inference"] is None
    assert measured["gpu_clock_mhz"] is None and measured["gpu_temp_c"] is None


def test_flops_count_nonzero_weights_and_rows() -> None:
    layer = nn.Linear(4, 3)
    with torch.no_grad():
        layer.weight[0] = 0  # 8 of 12 weights left
    x = torch.randn(1, 5, 4)  # one sample of 5 rows, like 5 patches

    assert count_linear_flops(layer, x) == 2 * 5 * 8

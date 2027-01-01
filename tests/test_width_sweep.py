"""Tests for src/width_sweep.py on the CPU, with stand-ins for the two sparse layers."""

import csv
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import src.measure as measure_mod
import src.run as run_mod
from src import width_sweep
from src.methods import two_four
from src.width_sweep import VARIANTS, Variant

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(measure_mod.WARMUP_SECONDS, "cpu", 0.0)
    monkeypatch.setitem(measure_mod.TIME_BUDGET_SECONDS, "cpu", 0.01)


def variants(convert) -> tuple[Variant, ...]:
    return (
        Variant("dense_fp32", 0.0, "fp32", None),
        Variant("snack_0.9", 0.9, "fp32", "dense_fp32", convert),
    )


def sweep(out: Path, convert=lambda layer: layer, **kw) -> list[str]:
    options = dict(widths=(128, 64), rows=(1, 8), variants=variants(convert)) | kw
    return width_sweep.sweep(out, CPU, "1234567", lambda _: None, **options)


def rows(out: Path) -> list[dict[str, str]]:
    with (out / "width_sweep.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def test_sweep_writes_every_size_and_the_speedup_over_dense(tmp_path: Path) -> None:
    assert sweep(tmp_path) == []

    written = rows(tmp_path)
    assert len(written) == 2 * 2 * 2  # layers x widths x rows
    by_key = {width_sweep.key(r): r for r in written}
    sparse, dense = by_key["snack_0.9", 128, 8], by_key["dense_fp32", 128, 8]
    ratio = float(dense["latency_ms_median"]) / float(sparse["latency_ms_median"])
    assert float(sparse["speedup"]) == pytest.approx(ratio)
    assert dense["speedup"] == ""
    assert int(sparse["flops_per_row"]) == 2 * (128 * 128 - int(0.9 * 128 * 128))
    table = (tmp_path / "summary.md").read_text()
    assert "| layer | rows | 64 | 128 |" in table and "| snack_0.9 | 8 |" in table


def test_sweep_resumes_and_still_finds_the_dense_layer(tmp_path: Path) -> None:
    sweep(tmp_path, variants=variants(None)[:1])
    assert sweep(tmp_path) == []
    written = rows(tmp_path)
    assert len(written) == 8 and all(r["speedup"] for r in written if r["layer"] == "snack_0.9")

    sweep(tmp_path)
    assert len(rows(tmp_path)) == 8


def test_wrong_output_is_reported_and_not_saved(tmp_path: Path) -> None:
    failed = sweep(tmp_path, convert=lambda layer: nn.Linear(layer.in_features, layer.out_features))
    assert len(failed) == 4
    assert {r["layer"] for r in rows(tmp_path)} == {"dense_fp32"}


def test_a_layer_that_cannot_be_built_does_not_stop_the_sweep(tmp_path: Path) -> None:
    def broken(_layer: nn.Linear) -> nn.Module:
        raise ImportError("no SNACK here")

    assert sweep(tmp_path, convert=broken) == ["snack_0.9 width 128", "snack_0.9 width 64"]
    assert len(rows(tmp_path)) == 4


def test_two_four_layer_is_built_with_the_two_four_pattern(monkeypatch) -> None:
    monkeypatch.setattr(two_four, "check_supported", lambda: None)
    variant = Variant("two_four", 0.5, "fp16", "dense_fp16", lambda layer: layer)
    zeros, layer = width_sweep.build(variant, 128, CPU)
    assert ((zeros.weight.reshape(-1, 4) != 0).sum(dim=1) == 2).all()
    assert torch.equal(zeros.weight, layer.weight) and layer.weight.dtype == torch.float16


def test_every_sparse_variant_comes_after_its_dense_layer() -> None:
    seen = set()
    for variant in VARIANTS:
        assert variant.dense is None or variant.dense in seen
        seen.add(variant.name)


def test_run1_includes_the_sweep_and_other_runs_do_not() -> None:
    assert run_mod.parse_args(["--preset", "run1"]).width_sweep
    assert not run_mod.parse_args(["--preset", "run1", "--no-width-sweep"]).width_sweep
    assert not run_mod.parse_args(["--preset", "run2"]).width_sweep
    assert not run_mod.parse_args(["--quick"]).width_sweep

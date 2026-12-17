"""Tests for src/interface.py and the reference method in src/methods/no_pruning.py.

    pytest tests/test_interface.py

Uses checkpoints/FordA_transformer_seed<k>.pt when it exists; otherwise a model is trained
in quick mode on the CPU first (a few seconds, FordA is downloaded if it is not in data/).
"""

import csv
import inspect
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import src.train as train_mod
from src.data import TimeSeriesDataset, load_dataset, make_dataloaders, quick_subset
from src.interface import (
    FINETUNE_EPOCHS,
    GPU_ONLY_COLUMNS,
    RAW_RESULTS_DIR,
    RESULT_COLUMNS,
    PrunedResult,
    PruneMethod,
    append_row,
    check_prune_args,
    checkpoint_name,
    checkpoint_paths,
    count_nonzero_weights,
    results_path,
    row_errors,
    sparsity_from_counts,
    validate_row,
)
from src.methods import no_pruning
from src.models import count_params, load_checkpoint, prunable_linears


def train_quick(out_dir: Path, seed: int = 0) -> Path:
    """Train a FordA Transformer in quick mode on the CPU; returns the checkpoint path."""
    dirs = ["--checkpoint-dir", str(out_dir), "--results-dir", str(out_dir)]
    args = train_mod.parse_args(["--quick", "--device", "cpu", "--seed", str(seed), *dirs])
    return Path(train_mod.train(args)["checkpoint"])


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


def test_no_pruning_follows_interface(model: nn.Module, forda: TimeSeriesDataset) -> None:
    loaders = make_dataloaders(forda, batch_size=32)
    x, _ = next(iter(loaders["test"]))
    with torch.no_grad():
        before = model(x)

    result = no_pruning.prune(model, 0.0, loaders["train"], loaders["val"], FINETUNE_EPOCHS)

    assert isinstance(result, PrunedResult)
    assert result.actual_sparsity == 0.0
    assert result.nonzero_params == count_params(model, only_prunable=True)
    assert result.precision == "fp32"
    with torch.no_grad():
        assert torch.equal(result.model(x), before)
    assert before.shape == (len(x), forda.n_classes)


def test_no_pruning_result_gives_valid_row(
    model: nn.Module, forda: TimeSeriesDataset, checkpoint: Path, tmp_path: Path
) -> None:
    loaders = make_dataloaders(forda, batch_size=32)
    result = no_pruning.prune(model, 0.0, loaders["train"], loaders["val"], FINETUNE_EPOCHS)
    test = train_mod.evaluate(result.model, loaders["test"], torch.device("cpu"))
    _, ckpt = load_checkpoint(checkpoint)
    row = cpu_row(
        seed=ckpt["seed"],
        actual_sparsity=result.actual_sparsity,
        nonzero_params=result.nonzero_params,
        precision=result.precision,
        batch_size=loaders["test"].batch_size,
        test_accuracy=test["acc"],
    )
    path = tmp_path / results_path("FordA", "transformer", "no_pruning", quick=True).name

    append_row(path, row)

    (written,) = read_csv(path)
    assert tuple(written) == RESULT_COLUMNS
    assert float(written["test_accuracy"]) == pytest.approx(test["acc"])
    assert int(written["nonzero_params"]) == result.nonzero_params


def test_no_pruning_has_prune_method_signature() -> None:
    expected = list(inspect.signature(PruneMethod.__call__).parameters)[1:]  # without self
    assert list(inspect.signature(no_pruning.prune).parameters) == expected


@pytest.mark.parametrize(("sparsity", "epochs"), [(0.5, 0), (0.0, -1)])
def test_no_pruning_rejects_bad_args(model: nn.Module, sparsity: float, epochs: int) -> None:
    with pytest.raises(ValueError):
        no_pruning.prune(model, sparsity, None, None, epochs)


def test_checkpoint_name_matches_train_py(
    forda: TimeSeriesDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train_mod, "load_dataset", lambda *a, **kw: forda)
    saved = train_quick(tmp_path, seed=3)
    assert saved.name == checkpoint_name("FordA", "transformer", 3).replace(".pt", "_quick.pt")


def test_checkpoint_paths_finds_all_seeds(tmp_path: Path) -> None:
    for name in [
        "FordA_transformer_seed2.pt",
        "FordA_transformer_seed0.pt",
        "FordA_transformer_seed1.pt",
        "FordA_transformer_seed0_quick.pt",
        "FordA_mlp_seed0.pt",
        "ElectricDevices_transformer_seed0.pt",
    ]:
        (tmp_path / name).touch()
    paths = checkpoint_paths("FordA", "transformer", tmp_path)
    assert list(paths) == [0, 1, 2]
    assert paths[1] == tmp_path / "FordA_transformer_seed1.pt"


def test_checkpoint_paths_rejects_unknown_names(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="dataset"):
        checkpoint_paths("forda", "transformer", tmp_path)
    with pytest.raises(ValueError, match="model"):
        checkpoint_paths("FordA", "cnn", tmp_path)


def test_sparsity_after_masking_half_of_every_layer(model: nn.Module) -> None:
    dense = count_params(model, only_prunable=True)
    with torch.no_grad():
        for layer in prunable_linears(model).values():
            layer.weight[: layer.out_features // 2] = 0
    nonzero = count_nonzero_weights(model)
    assert nonzero == dense // 2
    assert sparsity_from_counts(nonzero, dense) == 0.5


def test_sparsity_after_removing_a_block(model: nn.Module) -> None:
    dense = count_params(model, only_prunable=True)
    n_blocks = len(model.blocks)
    del model.blocks[0]
    sparsity = sparsity_from_counts(count_nonzero_weights(model), dense)
    assert sparsity == pytest.approx(1 / n_blocks)


@pytest.mark.parametrize(("nonzero", "dense"), [(5, 0), (11, 10), (-1, 10), (5, 10.0)])
def test_sparsity_from_counts_rejects_bad_counts(nonzero: int, dense: int) -> None:
    with pytest.raises(ValueError):
        sparsity_from_counts(nonzero, dense)


@pytest.mark.parametrize(("sparsity", "epochs"), [(0.6, 10), (0.0, 10), (0.5, -1), (0.5, 2.5)])
def test_check_prune_args_rejects(sparsity: float, epochs: int) -> None:
    with pytest.raises(ValueError):
        check_prune_args(sparsity, epochs)


def test_check_prune_args_accepts_targets() -> None:
    for sparsity in (0.5, 0.75, 0.9):
        check_prune_args(sparsity, FINETUNE_EPOCHS)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "int8"},
        {"actual_sparsity": 1.5},
        {"actual_sparsity": float("nan")},
        {"nonzero_params": -1},
        {"nonzero_params": 10.0},
        {"model": "not a model"},
    ],
)
def test_pruned_result_rejects_bad_values(changes: dict[str, object]) -> None:
    fields = {"model": nn.Linear(2, 2), "actual_sparsity": 0.5, "precision": "fp16"}
    with pytest.raises((ValueError, TypeError)):
        PrunedResult(**(fields | {"nonzero_params": 2} | changes))


def test_example_rows_have_exactly_the_result_columns() -> None:
    assert list(make_row()) == list(RESULT_COLUMNS)
    assert "device" in RESULT_COLUMNS


def test_valid_rows_pass() -> None:
    validate_row(make_row())
    validate_row(cpu_row())
    validate_row(make_row(device="cpu"))  # a CPU row may still fill the GPU columns


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("dataset", "forda"),
        ("model", "cnn"),
        ("method", "Magnitude Pruning"),
        ("target_sparsity", 0.6),
        ("actual_sparsity", 1.2),
        ("seed", -1),
        ("precision", "int8"),
        ("device", "mps"),
        ("batch_size", 0),
        ("test_accuracy", 91.0),
        ("test_accuracy", float("nan")),
        ("latency_ms_median", 0.0),
        ("latency_ms_iqr", -0.1),
        ("peak_memory_mb", None),
        ("flops", 1.5),
        ("nonzero_params", True),
        ("gpu_temp_c", 300.0),
        ("timestamp", "17/12/2026"),
        ("git_commit", "main"),
    ],
)
def test_bad_value_is_rejected(column: str, value: object) -> None:
    with pytest.raises(ValueError, match=column):
        validate_row(make_row(**{column: value}))


@pytest.mark.parametrize("column", GPU_ONLY_COLUMNS)
def test_gpu_columns_are_required_on_cuda(column: str) -> None:
    with pytest.raises(ValueError, match=f"{column} is required when device is 'cuda'"):
        validate_row(make_row(**{column: None}))


def test_missing_and_unknown_columns_are_rejected() -> None:
    row = make_row(notes="x")
    del row["flops"]
    errors = row_errors(row)
    assert "missing column 'flops'" in errors
    assert "unknown column 'notes'" in errors


def test_all_problems_are_reported_at_once() -> None:
    assert len(row_errors(make_row(seed=-1, precision="int8", batch_size=0))) == 3


def test_results_path_separates_quick_and_real_runs() -> None:
    quick = results_path("FordA", "transformer", "no_pruning", quick=True)
    real = results_path("FordA", "transformer", "no_pruning", quick=False)
    assert quick.parent.name == "quick" and real.parent.name == "raw"
    assert real.name == "FordA_transformer_no_pruning.csv"


def test_results_path_rejects_bad_method_name() -> None:
    with pytest.raises(ValueError, match="method"):
        results_path("FordA", "transformer", "No Pruning", quick=True)


def test_append_row_writes_header_once(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    append_row(path, make_row(seed=0))
    append_row(path, cpu_row(seed=1))
    rows = read_csv(path)
    assert [r["seed"] for r in rows] == ["0", "1"]
    assert rows[1]["gpu_clock_mhz"] == ""
    assert path.read_text().count("dataset,model,method") == 1


def test_append_row_refuses_a_file_with_other_columns(tmp_path: Path) -> None:
    path = tmp_path / "old.csv"
    path.write_text("dataset,model,accuracy\nFordA,mlp,0.8\n")
    with pytest.raises(ValueError, match="different columns"):
        append_row(path, make_row())


def test_append_row_refuses_cpu_rows_in_raw_results() -> None:
    path = RAW_RESULTS_DIR / "FordA_transformer_should_not_be_written.csv"
    with pytest.raises(ValueError, match="CPU results"):
        append_row(path, cpu_row())
    assert not path.exists()


def test_append_row_validates_first(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    with pytest.raises(ValueError):
        append_row(path, make_row(seed=-1))
    assert not path.exists()

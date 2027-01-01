"""The shared interface between a trained checkpoint, a pruning method and the results.

    from src.interface import FINETUNE_EPOCHS, PrunedResult, append_row, results_path

Every method is one function with the signature of `PruneMethod`: it gets an unpruned
model and returns a `PrunedResult`. Each measurement of a pruned model is one CSV row
with the columns in `RESULT_COLUMNS`. The rules and the reasons are in docs/interface.md;
src/methods/no_pruning.py is a complete example.
"""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data import DATASETS
from src.models import MODEL_KINDS, prunable_linears

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = ROOT / "checkpoints"
RAW_RESULTS_DIR = ROOT / "results" / "raw"
QUICK_RESULTS_DIR = ROOT / "results" / "quick"
EXPLAIN_RESULTS_DIR = ROOT / "results" / "explain"

TARGET_SPARSITIES: tuple[float, ...] = (0.5, 0.75, 0.9)
FINETUNE_EPOCHS = 10  # default, to be confirmed by the group
PRECISIONS: tuple[str, ...] = ("fp32", "fp16")
DEVICES: tuple[str, ...] = ("cpu", "cuda")
# Only a CPU run may leave these empty: there is no GPU to read them from.
GPU_ONLY_COLUMNS: tuple[str, ...] = ("energy_j_per_inference", "gpu_clock_mhz", "gpu_temp_c")

METHOD_NAME = re.compile(r"[a-z0-9_]+")
GIT_COMMIT = re.compile(r"[0-9a-f]{7,40}")


@dataclass
class PrunedResult:
    """What every pruning method returns.

    `model` is called as model(x) -> logits, like the unpruned model. `actual_sparsity`
    and `nonzero_params` are counted over the weights of prunable_linears() of the
    unpruned model (see `sparsity_from_counts`).
    """

    model: nn.Module
    actual_sparsity: float
    precision: str
    nonzero_params: int

    def __post_init__(self) -> None:
        if not isinstance(self.model, nn.Module):
            raise TypeError(f"model must be an nn.Module, got {type(self.model).__name__}")
        if not _is_number(self.actual_sparsity) or not 0.0 <= self.actual_sparsity <= 1.0:
            raise ValueError(f"actual_sparsity must be in [0, 1], got {self.actual_sparsity!r}")
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {self.precision!r}")
        if not _is_count(self.nonzero_params):
            raise ValueError(
                f"nonzero_params must be a non-negative int, got {self.nonzero_params!r}"
            )


class PruneMethod(Protocol):
    """The signature of every pruning method; see docs/interface.md."""

    def __call__(
        self,
        model: nn.Module,
        sparsity: float,
        train_loader: DataLoader,
        val_loader: DataLoader,
        finetune_epochs: int,
    ) -> PrunedResult: ...


def check_prune_args(
    sparsity: float, finetune_epochs: int, allowed: tuple[float, ...] = TARGET_SPARSITIES
) -> None:
    """Raise ValueError unless `sparsity` is one of `allowed` and `finetune_epochs` >= 0."""
    if sparsity not in allowed:
        raise ValueError(f"sparsity must be one of {allowed}, got {sparsity!r}")
    if not _is_count(finetune_epochs):
        raise ValueError(f"finetune_epochs must be a non-negative int, got {finetune_epochs!r}")


def count_nonzero_weights(model: nn.Module) -> int:
    """Non-zero weights (biases excluded) of the nn.Linear layers in prunable_linears(model).

    Works for masked, shrunk and removed layers. A method that replaces nn.Linear by
    another module (SNACK) must count its own non-zero weights.
    """
    with torch.no_grad():
        return sum(
            int(torch.count_nonzero(layer.weight)) for layer in prunable_linears(model).values()
        )


def sparsity_from_counts(nonzero_params: int, dense_params: int) -> float:
    """Fraction of prunable weights removed.

    `dense_params` is count_params(model, only_prunable=True) of the model before
    pruning, so the denominator is the same for every method.
    """
    if not _is_count(dense_params) or dense_params == 0:
        raise ValueError(f"dense_params must be a positive int, got {dense_params!r}")
    if not _is_count(nonzero_params) or nonzero_params > dense_params:
        raise ValueError(f"nonzero_params must be in [0, {dense_params}], got {nonzero_params!r}")
    return 1.0 - nonzero_params / dense_params


def checkpoint_name(dataset: str, model: str, seed: int | str) -> str:
    """File name src/train.py gives a checkpoint: <dataset>_<model>_seed<k>.pt."""
    return f"{dataset}_{model}_seed{seed}.pt"


def checkpoint_paths(
    dataset: str, model: str, checkpoint_dir: str | Path = CHECKPOINT_DIR
) -> dict[int, Path]:
    """All trained seeds of one dataset and model as {seed: path}, sorted by seed.

    Quick-mode checkpoints (<name>_quick.pt) are left out.
    """
    _check_choice("dataset", dataset, DATASETS)
    _check_choice("model", model, MODEL_KINDS)
    stem_before_seed = checkpoint_name(dataset, model, "").removesuffix(".pt")
    found = {}
    for path in Path(checkpoint_dir).glob(checkpoint_name(dataset, model, "*")):
        seed = path.stem.removeprefix(stem_before_seed)
        if seed.isdigit():
            found[int(seed)] = path
    return dict(sorted(found.items()))


def results_path(dataset: str, model: str, method: str, quick: bool) -> Path:
    """results/raw/<dataset>_<model>_<method>.csv, or results/quick/... for quick/CPU runs."""
    _check_choice("dataset", dataset, DATASETS)
    _check_choice("model", model, MODEL_KINDS)
    if not METHOD_NAME.fullmatch(method):
        raise ValueError(f"method must be lowercase letters, digits and _, got {method!r}")
    folder = QUICK_RESULTS_DIR if quick else RAW_RESULTS_DIR
    return folder / f"{dataset}_{model}_{method}.csv"


def explain_path(dataset: str, model: str, method: str, folder: str | Path) -> Path:
    """<folder>/<dataset>_<model>_<method>.csv, the explanation rows of one method."""
    return Path(folder) / results_path(dataset, model, method, quick=True).name


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_iso_time(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def _check_choice(name: str, value: object, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")


# Column name -> (check, description for the error message), in CSV column order.
COLUMN_RULES: dict[str, tuple[Callable[[object], bool], str]] = {
    "dataset": (lambda v: v in DATASETS, f"one of {DATASETS}"),
    "model": (lambda v: v in MODEL_KINDS, f"one of {MODEL_KINDS}"),
    "method": (
        lambda v: isinstance(v, str) and bool(METHOD_NAME.fullmatch(v)),
        "lowercase letters, digits and _",
    ),
    "target_sparsity": (
        lambda v: _is_number(v) and v in (0.0, *TARGET_SPARSITIES),
        f"one of {(0.0, *TARGET_SPARSITIES)}",
    ),
    "actual_sparsity": (lambda v: _is_number(v) and 0.0 <= v <= 1.0, "a number in [0, 1]"),
    "seed": (_is_count, "a non-negative int"),
    "precision": (lambda v: v in PRECISIONS, f"one of {PRECISIONS}"),
    "device": (lambda v: v in DEVICES, f"one of {DEVICES}"),
    "batch_size": (lambda v: _is_count(v) and v > 0, "a positive int"),
    "test_accuracy": (lambda v: _is_number(v) and 0.0 <= v <= 1.0, "a number in [0, 1]"),
    "latency_ms_median": (lambda v: _is_number(v) and v > 0, "a positive number"),
    "latency_ms_iqr": (lambda v: _is_number(v) and v >= 0, "a non-negative number"),
    "energy_j_per_inference": (lambda v: _is_number(v) and v > 0, "a positive number"),
    "peak_memory_mb": (lambda v: _is_number(v) and v > 0, "a positive number"),
    "flops": (lambda v: _is_count(v) and v > 0, "a positive int"),
    "nonzero_params": (_is_count, "a non-negative int"),
    "gpu_clock_mhz": (lambda v: _is_number(v) and v > 0, "a positive number"),
    "gpu_temp_c": (lambda v: _is_number(v) and 0 < v < 120, "a number in (0, 120)"),
    "timestamp": (_is_iso_time, "an ISO 8601 time, e.g. 2026-12-17T14:03:00"),
    "git_commit": (
        lambda v: isinstance(v, str) and bool(GIT_COMMIT.fullmatch(v)),
        "a commit hash of 7 to 40 lowercase hex characters",
    ),
}
RESULT_COLUMNS: tuple[str, ...] = tuple(COLUMN_RULES)


def _in_unit_interval(value: object) -> bool:
    return _is_number(value) and 0.0 <= value <= 1.0


# The explanation rows of src/explain.py: one row per model, see docs/interface.md.
_SHARED_COLUMNS = ("dataset", "model", "method", "target_sparsity", "actual_sparsity", "seed")
EXPLAIN_COLUMN_RULES: dict[str, tuple[Callable[[object], bool], str]] = {
    **{column: COLUMN_RULES[column] for column in _SHARED_COLUMNS},
    "n_samples": (lambda v: _is_count(v) and v > 0, "a positive int"),
    "spearman_mean": (lambda v: _is_number(v) and -1.0 <= v <= 1.0, "a number in [-1, 1]"),
    "spearman_std": (lambda v: _is_number(v) and v >= 0, "a non-negative number"),
    "top10_overlap_mean": (_in_unit_interval, "a number in [0, 1]"),
    "top10_overlap_std": (lambda v: _is_number(v) and v >= 0, "a non-negative number"),
    "deletion_auc": (_in_unit_interval, "a number in [0, 1]"),
    "deletion_auc_random": (_in_unit_interval, "a number in [0, 1]"),
    "subset_accuracy": (_in_unit_interval, "a number in [0, 1]"),
    "timestamp": COLUMN_RULES["timestamp"],
    "git_commit": COLUMN_RULES["git_commit"],
}
EXPLAIN_COLUMNS: tuple[str, ...] = tuple(EXPLAIN_COLUMN_RULES)


def row_errors(
    row: Mapping[str, object],
    rules: Mapping[str, tuple[Callable[[object], bool], str]] = COLUMN_RULES,
) -> list[str]:
    """Everything wrong with a row, as readable messages; empty if the row is fine.

    `rules` is COLUMN_RULES for result rows or EXPLAIN_COLUMN_RULES for explanation rows.
    """
    missing = [c for c in rules if c not in row]
    extra = [c for c in row if c not in rules]
    errors = [f"missing column {c!r}" for c in missing] + [f"unknown column {c!r}" for c in extra]
    for column, (check, description) in rules.items():
        if column in missing:
            continue
        value = row[column]
        if value is None and column in GPU_ONLY_COLUMNS:
            if row.get("device") == "cuda":
                errors.append(f"{column} is required when device is 'cuda'")
        elif not check(value):
            errors.append(f"{column} must be {description}, got {value!r}")
    return errors


def validate_row(
    row: Mapping[str, object],
    rules: Mapping[str, tuple[Callable[[object], bool], str]] = COLUMN_RULES,
) -> None:
    """Raise ValueError listing every problem if `row` does not follow `rules`."""
    errors = row_errors(row, rules)
    if errors:
        raise ValueError("invalid result row: " + "; ".join(errors))


def append_row(path: str | Path, row: Mapping[str, object]) -> Path:
    """Validate `row` and append it to the CSV at `path`, writing the header for a new file.

    Empty values (None) are written as empty cells. CPU rows are refused in results/raw/.
    """
    validate_row(row)
    path = Path(path)
    if row["device"] == "cpu" and path.resolve().parent == RAW_RESULTS_DIR.resolve():
        raise ValueError(f"CPU results go to {QUICK_RESULTS_DIR}, not {RAW_RESULTS_DIR}")
    return _write_row(path, row, RESULT_COLUMNS)


def append_explain_row(path: str | Path, row: Mapping[str, object]) -> Path:
    """Validate an explanation row against EXPLAIN_COLUMN_RULES and append it to `path`."""
    validate_row(row, EXPLAIN_COLUMN_RULES)
    return _write_row(Path(path), row, EXPLAIN_COLUMNS)


def _write_row(path: Path, row: Mapping[str, object], columns: tuple[str, ...]) -> Path:
    is_new = not path.exists() or path.stat().st_size == 0
    if not is_new:
        _check_header(path, columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    return path


def _check_header(path: Path, columns: tuple[str, ...]) -> None:
    with path.open(newline="") as f:
        header = tuple(next(csv.reader(f), ()))
    if header != columns:
        raise ValueError(
            f"{path} has different columns than this row; "
            "write to a new file instead of mixing formats"
        )

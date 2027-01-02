"""Tests for the run script, src/run.py.

    pytest tests/test_run.py

Every run is a quick-mode CPU run on the FordA Transformer from tests/conftest.py, with
one sparsity, written to a temporary folder. Extra methods are added to the registry with
monkeypatch to test failures, derived methods and fp16.
"""

import copy
import itertools
import logging
import shutil
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import src.explain as explain
import src.run as run_mod
from src.data import TimeSeriesDataset
from src.interface import PrunedResult, count_nonzero_weights, validate_row
from src.methods import masking
from src.run import Job, Method
from tests.helpers import read_csv

SPARSITY = 0.5


@pytest.fixture
def written_rows(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """Every row the run script writes, as it was passed to append_row."""
    rows: list[dict[str, object]] = []
    append_row = run_mod.append_row

    def record(path: Path, row: dict[str, object]) -> Path:
        rows.append(row)
        return append_row(path, row)

    monkeypatch.setattr(run_mod, "append_row", record)
    return rows


def quick_run(
    out: Path, checkpoint_dir: Path, *methods: str, options: tuple[str, ...] = ()
) -> run_mod.Summary:
    argv = ["--quick", "--models", "transformer", "--sparsities", str(SPARSITY), *options]
    argv += ["--device", "cpu", "--out", str(out), "--checkpoint-dir", str(checkpoint_dir)]
    return run_mod.run(run_mod.parse_args([*argv, "--methods", *methods]))


def job(method: str, sparsity: float = SPARSITY) -> Job:
    return Job("FordA", "transformer", 0, method, sparsity)


def weights(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def same_weights(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def cpu_settings(out_dir: Path) -> run_mod.Settings:
    """Settings of a normal (not quick) run on the CPU."""
    return run_mod.Settings(
        device=torch.device("cpu"),
        out_dir=out_dir,
        quick=False,
        finetune_epochs=0,
        batch_sizes=(1,),
        git_commit="1234567",
    )


def add_method(monkeypatch: pytest.MonkeyPatch, name: str, method: Method) -> None:
    monkeypatch.setitem(run_mod.METHODS, name, method)


def record_masking(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, torch.Tensor]]:
    """Make the registry's masking store the weights of every model it prunes."""
    pruned: list[dict[str, torch.Tensor]] = []

    def prune_and_record(*args: object) -> PrunedResult:
        result = masking.prune(*args)
        pruned.append(weights(result.model))
        return result

    add_method(monkeypatch, "masking", Method(prune_and_record))
    return pruned


def record_derived_input(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, torch.Tensor]]:
    """Add a CPU method `converted` derived from masking that stores the model it gets."""
    received: list[dict[str, torch.Tensor]] = []

    def derive(model: nn.Module) -> PrunedResult:
        received.append(weights(model))
        plain = masking.make_permanent(model)
        return PrunedResult(plain, SPARSITY, "fp32", count_nonzero_weights(plain))

    add_method(monkeypatch, "converted", Method(None, derived_from="masking", derive=derive))
    return received


def test_quick_run_writes_valid_rows(
    tmp_path: Path, checkpoint_dir: Path, written_rows: list[dict[str, object]]
) -> None:
    summary = quick_run(tmp_path, checkpoint_dir, "masking", "neurons", "layers")

    assert summary.failed == []
    assert summary.done == 4  # no_pruning is always added
    assert {row["method"] for row in written_rows} == {"no_pruning", "masking", "neurons", "layers"}
    for row in written_rows:
        validate_row(row)
    assert len(list(tmp_path.glob("FordA_transformer_*.csv"))) == 4
    assert len(list(tmp_path.glob("run_*.log"))) == 1


def test_resume_skips_finished_rows(tmp_path: Path, checkpoint_dir: Path) -> None:
    quick_run(tmp_path, checkpoint_dir, "masking")
    csv_path = tmp_path / "FordA_transformer_masking.csv"
    lines_before = csv_path.read_text().splitlines()

    summary = quick_run(tmp_path, checkpoint_dir, "masking")

    assert summary.done == 0 and summary.failed == []
    assert {reason for _, reason in summary.skipped} == {"already in the results"}
    assert csv_path.read_text().splitlines() == lines_before


def test_failing_method_is_logged_and_run_goes_on(
    tmp_path: Path, checkpoint_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> PrunedResult:
        raise RuntimeError("broken on purpose")

    add_method(monkeypatch, "broken", Method(broken))

    summary = quick_run(tmp_path, checkpoint_dir, "broken", "masking")

    assert summary.failed == [job("broken")]
    assert summary.done == 2  # no_pruning and masking
    (log_file,) = tmp_path.glob("run_*.log")
    log_text = log_file.read_text()
    assert "broken on purpose" in log_text and "Traceback" in log_text
    assert not (tmp_path / "FordA_transformer_broken.csv").exists()


def test_derived_method_gets_the_masked_weights(
    tmp_path: Path, checkpoint_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pruned = record_masking(monkeypatch)
    received = record_derived_input(monkeypatch)

    summary = quick_run(tmp_path, checkpoint_dir, "converted")  # masking is added as its base

    assert summary.done == 3 and summary.failed == []
    assert len(pruned) == 1 and len(received) == 1
    assert same_weights(received[0], pruned[0])


@pytest.mark.parametrize("saved_model_lost", [False, True])
def test_derived_method_after_resume_gets_the_masked_weights(
    tmp_path: Path, checkpoint_dir: Path, monkeypatch: pytest.MonkeyPatch, saved_model_lost: bool
) -> None:
    pruned = record_masking(monkeypatch)
    quick_run(tmp_path, checkpoint_dir, "masking")  # the run stops before the derived method
    if saved_model_lost:
        shutil.rmtree(tmp_path / "models")
    received = record_derived_input(monkeypatch)

    summary = quick_run(tmp_path, checkpoint_dir, "converted")

    assert (job("masking"), "already in the results") in summary.skipped
    assert len(pruned) == (2 if saved_model_lost else 1)  # pruned again only if lost
    assert same_weights(received[0], pruned[0])  # the model whose row is in the CSV


def test_pruning_is_seeded_per_combination(
    model: nn.Module, forda: TimeSeriesDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def random_method(model: nn.Module, sparsity: float, train_loader, *args) -> PrunedResult:
        x, _ = next(iter(train_loader))  # depends on the shuffle order
        marker = nn.Linear(1, 1)  # depends on the global random state
        with torch.no_grad():
            marker.weight += x.sum()
        return PrunedResult(marker, 0.0, "fp32", 1)

    add_method(monkeypatch, "random", Method(random_method))
    loaded = run_mod.Loaded(model=model, data=forda)
    settings = cpu_settings(tmp_path)

    disturbances = itertools.count()

    def pruned_weights(job: Job) -> dict[str, torch.Tensor]:
        torch.manual_seed(next(disturbances))  # a different global random state every time
        return weights(run_mod.prune(job, loaded, settings).model)

    first = pruned_weights(job("random"))
    assert same_weights(pruned_weights(job("random")), first)
    assert not same_weights(pruned_weights(job("random", 0.75)), first)


def test_gpu_methods_are_skipped_in_quick_mode(tmp_path: Path, checkpoint_dir: Path) -> None:
    summary = quick_run(tmp_path, checkpoint_dir, "snack")

    assert summary.failed == []
    (reason,) = [reason for j, reason in summary.skipped if j == job("snack")]
    assert "needs a CUDA GPU" in reason
    assert not (tmp_path / "FordA_transformer_snack.csv").exists()


def test_gpu_methods_are_skipped_on_cpu(tmp_path: Path) -> None:
    reason = run_mod.run_job(job("snack"), loaded=None, settings=cpu_settings(tmp_path))
    assert "needs a CUDA GPU" in reason


def test_fp16_method_is_evaluated_and_measured_in_fp16(
    tmp_path: Path,
    checkpoint_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    written_rows: list[dict[str, object]],
) -> None:
    def half(model: nn.Module, *args: object) -> PrunedResult:
        nonzero = count_nonzero_weights(model)
        return PrunedResult(copy.deepcopy(model).half(), 0.0, "fp16", nonzero)

    add_method(monkeypatch, "half", Method(half))

    summary = quick_run(tmp_path, checkpoint_dir, "half")

    assert summary.failed == []
    (row,) = [row for row in written_rows if row["method"] == "half"]
    assert row["precision"] == "fp16"
    validate_row(row)


@pytest.mark.parametrize(
    ("argv", "on"),
    [([], False), (["--preset", "run1"], True), (["--preset", "run2"], True)],
)
def test_presets_save_explain_and_push(argv: list[str], on: bool) -> None:
    args = run_mod.parse_args(argv)
    assert args.save_models is on and args.explain is on and args.push_results is on


def test_results_are_pushed_at_the_very_end(
    tmp_path: Path, checkpoint_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = []

    def record(out_dir: Path, preset: str | None) -> None:
        log_closed = not logging.getLogger("src").handlers
        pushed.append((out_dir, preset, log_closed))

    monkeypatch.setattr(run_mod, "push_results", record)

    quick_run(tmp_path, checkpoint_dir, "masking", options=("--push-results",))

    assert pushed == [(tmp_path, None, True)]


def test_explanations_run_on_the_saved_models_at_the_end(
    tmp_path: Path, checkpoint_dir: Path
) -> None:
    summary = quick_run(tmp_path, checkpoint_dir, "masking", options=("--save-models", "--explain"))

    assert summary.failed == []
    for method in ("no_pruning", "masking"):
        (row,) = read_csv(tmp_path / "explain" / f"FordA_transformer_{method}.csv")
        assert float(row["target_sparsity"]) == (0.0 if method == "no_pruning" else SPARSITY)
    assert (tmp_path / "explain" / "attributions_FordA_transformer_seed0.png").is_file()
    (log_file,) = tmp_path.glob("run_*.log")
    assert "spearman" in log_file.read_text()


def test_failing_explanations_are_logged_and_keep_the_results(
    tmp_path: Path, checkpoint_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(args: object) -> None:
        raise RuntimeError("broken on purpose")

    monkeypatch.setattr(explain, "explain_models", broken)

    summary = quick_run(tmp_path, checkpoint_dir, "masking", options=("--save-models", "--explain"))

    assert summary.failed == ["explanations"]
    assert (tmp_path / "FordA_transformer_masking.csv").exists()
    (log_file,) = tmp_path.glob("run_*.log")
    assert "broken on purpose" in log_file.read_text()

"""Tests for the explanations, src/explain.py, and the dense models src/run.py saves for it.

    pytest tests/test_explain.py

Uses the FordA Transformer from tests/conftest.py on the CPU. The end-to-end tests run
the quick mode (src.run --quick --save-models, then the explanations) once, in a
temporary folder, with masking and layer removal at one sparsity.
"""

import shutil
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import src.explain as explain
import src.run as run_mod
from src.data import TimeSeriesDataset
from src.explain import (
    DELETION_FRACTIONS,
    attributions,
    deletion_curve,
    explain_subset,
    importance,
    load_saved_model,
    spearman_per_series,
    top_overlap_per_series,
    true_class_probability,
)
from src.interface import (
    EXPLAIN_COLUMN_RULES,
    PrunedResult,
    checkpoint_name,
    count_nonzero_weights,
    validate_row,
)
from src.methods import masking
from src.models import prunable_linears
from src.run import DENSE_MODELS, Job, Method

SPARSITY = 0.5
N_SERIES = 8
N_STEPS = 4


@pytest.fixture
def subset(forda: TimeSeriesDataset) -> explain.Subset:
    return explain_subset(forda, N_SERIES)


def job(method: str, sparsity: float = SPARSITY) -> Job:
    return Job("FordA", "transformer", 0, method, sparsity)


def explain_argv(folder: Path) -> list[str]:
    argv = ["--quick", "--models", "transformer", "--sparsities", str(SPARSITY), "--plot"]
    argv += ["--run-dir", str(folder / "run"), "--out", str(folder / "explain")]
    return [*argv, "--checkpoint-dir", str(folder / "checkpoints")]


@pytest.fixture(scope="module")
def quick_explained(
    checkpoint: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, tuple[int, int], list[dict[str, object]]]:
    """(folder, (done, skipped), rows written) of one quick run."""
    folder = tmp_path_factory.mktemp("explain")
    (folder / "checkpoints").mkdir()
    shutil.copy(checkpoint, folder / "checkpoints" / checkpoint_name("FordA", "transformer", 0))
    rows: list[dict[str, object]] = []
    append = explain.append_explain_row

    def record(path: Path, row: dict[str, object]) -> Path:
        rows.append(row)
        return append(path, row)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(explain, "append_explain_row", record)
        counts = explain.run(explain.parse_args(explain_argv(folder)))
    return folder, counts, rows


class NotLinear(nn.Module):
    """Stands in for a SNACK layer: the same function, but not an nn.Linear."""

    def __init__(self, layer: nn.Linear) -> None:
        super().__init__()
        self.register_buffer("weight", layer.weight.detach().clone())
        self.register_buffer("bias", layer.bias.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


def fake_snack(masked_model: nn.Module) -> PrunedResult:
    """Convert a masked model like snack.from_masked does, to layers that are not nn.Linear."""
    model = masking.make_permanent(masked_model)
    nonzero = count_nonzero_weights(model)
    for name, layer in prunable_linears(model).items():
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, NotLinear(layer))
    return PrunedResult(model, SPARSITY, "fp32", nonzero)


def test_attributions_have_one_value_per_real_time_step(
    model: nn.Module, forda: TimeSeriesDataset, subset: explain.Subset
) -> None:
    attr = attributions(model, subset, N_STEPS)

    assert forda.length > forda.orig_length  # FordA is padded from 500 to 512 steps
    assert attr.shape == (N_SERIES, forda.n_channels, forda.orig_length)
    assert importance(attr).shape == (N_SERIES, forda.orig_length)


def test_model_compared_with_itself_gives_spearman_and_overlap_1(
    model: nn.Module, subset: explain.Subset
) -> None:
    imp = importance(attributions(model, subset, N_STEPS))

    assert spearman_per_series(imp, imp) == pytest.approx([1.0] * N_SERIES)
    assert top_overlap_per_series(imp, imp) == pytest.approx([1.0] * N_SERIES)


def test_deletion_curve_starts_at_the_original_probability(
    model: nn.Module, subset: explain.Subset
) -> None:
    order = importance(attributions(model, subset, N_STEPS)).argsort(dim=1, descending=True)

    curve = deletion_curve(model, subset, order)

    assert curve.shape == (N_SERIES, len(DELETION_FRACTIONS))
    torch.testing.assert_close(curve[:, 0], true_class_probability(model, subset.x, subset.y))


@pytest.mark.parametrize("method", ["masking", "layers"])
def test_saved_model_loads_back_with_the_same_predictions(
    method: str,
    model: nn.Module,
    forda: TimeSeriesDataset,
    loaders: dict[str, DataLoader],
    tmp_path: Path,
) -> None:
    result = run_mod.METHODS[method].prune(model, SPARSITY, loaders["train"], loaders["val"], 0)
    settings = run_mod.Settings(torch.device("cpu"), tmp_path, True, 0, (1,), "1234567", True)

    path = run_mod.save_dense_model(job(method), result, run_mod.Loaded(model, forda), settings)
    saved = load_saved_model(path)

    assert len(saved.model.blocks) == len(result.model.blocks)
    assert saved.actual_sparsity == result.actual_sparsity
    x = torch.from_numpy(forda.X_test)
    with torch.no_grad():
        torch.testing.assert_close(saved.model(x), result.model.eval()(x))


def test_snack_is_explained_through_its_masked_model(
    tmp_path: Path,
    checkpoint_dir: Path,
    subset: explain.Subset,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    derived = Method(None, derived_from="masking", derive=fake_snack)
    monkeypatch.setitem(run_mod.METHODS, "fake_snack", derived)
    argv = ["--quick", "--save-models", "--models", "transformer", "--sparsities", str(SPARSITY)]
    argv += ["--out", str(tmp_path), "--checkpoint-dir", str(checkpoint_dir)]

    summary = run_mod.run(run_mod.parse_args([*argv, "--methods", "fake_snack"]))

    assert summary.failed == []
    models = {
        m: load_saved_model(run_mod.saved_model_path(tmp_path, job(m), DENSE_MODELS)).model
        for m in ("masking", "fake_snack")
    }
    assert not any(isinstance(m, NotLinear) for m in models["fake_snack"].modules())
    torch.testing.assert_close(
        attributions(models["fake_snack"], subset, N_STEPS),
        attributions(models["masking"], subset, N_STEPS),
        rtol=0,
        atol=0,
    )


def test_quick_mode_explains_unpruned_masking_and_layers(
    quick_explained: tuple[Path, tuple[int, int], list[dict[str, object]]],
) -> None:
    folder, (done, skipped), rows = quick_explained

    assert (done, skipped) == (3, 0)
    assert [row["method"] for row in rows] == ["no_pruning", "masking", "layers"]
    for row in rows:
        validate_row(row, EXPLAIN_COLUMN_RULES)
    reference = rows[0]
    assert reference["spearman_mean"] == pytest.approx(1.0)
    assert reference["top10_overlap_mean"] == pytest.approx(1.0)
    assert (folder / "explain" / "attributions_FordA_transformer_seed0.png").is_file()


def test_resume_skips_models_already_explained(
    quick_explained: tuple[Path, tuple[int, int], list[dict[str, object]]],
) -> None:
    folder, _, _ = quick_explained

    assert explain.run(explain.parse_args(explain_argv(folder))) == (0, 3)

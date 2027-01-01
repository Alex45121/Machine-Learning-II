"""Tests for method 3, 2:4 sparsity (src/methods/two_four.py).

    python -m pytest tests/test_two_four.py

The tests marked `needs_two_four` run the real CUTLASS layers: they need a GPU in Linux
(WSL2) and skip elsewhere. The others run on the CPU.
"""

import copy

import pytest
import torch
import torch.nn as nn

from src.data import TimeSeriesDataset
from src.measure import count_flops
from src.methods import no_pruning, two_four
from src.models import ModelConfig, build_model, count_params, prunable_linears


def unsupported() -> str:
    try:
        two_four.check_supported()
    except RuntimeError as e:
        return str(e)
    return ""


needs_two_four = pytest.mark.skipif(bool(unsupported()), reason=unsupported() or "supported")


@pytest.fixture
def without_compressing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the whole method on the CPU, leaving out only the CUTLASS compression."""
    monkeypatch.setattr(two_four, "check_supported", lambda: None)
    monkeypatch.setattr(two_four, "compress", lambda model: model)


def zeros_per_group(weight: torch.Tensor) -> torch.Tensor:
    return (weight.reshape(-1, 4) == 0).sum(dim=1)


def test_mask_keeps_the_two_largest_of_every_four() -> None:
    weight = torch.tensor([[1.0, -4.0, 2.0, 3.0, 0.1, 0.0, -0.2, 0.3]])
    assert two_four.two_four_mask(weight).tolist() == [[0, 1, 0, 1, 0, 0, 1, 1]]


def test_mask_keeps_exactly_two_when_values_are_equal() -> None:
    mask = two_four.two_four_mask(torch.ones(32, 64))
    assert (mask.reshape(-1, 4).sum(dim=1) == 2).all()


def test_mask_rejects_rows_that_do_not_split_in_four() -> None:
    with pytest.raises(ValueError, match="divisible by 4"):
        two_four.two_four_mask(torch.ones(4, 6))


def test_compress_rejects_shapes_cutlass_cannot_store() -> None:
    with pytest.raises(ValueError, match="divisible by 32"):
        two_four.compress_linear(nn.Linear(64, 48).half())


@pytest.mark.parametrize("kind, width", [("transformer", 128), ("mlp", 256)])
def test_every_prunable_layer_has_a_shape_cutlass_can_store(kind: str, width: int) -> None:
    cfg = ModelConfig(kind=kind, n_channels=1, length=512, n_classes=2, width=width)
    for layer in prunable_linears(build_model(cfg)).values():
        assert layer.out_features % two_four.ROWS_MULTIPLE_OF == 0
        assert layer.in_features % two_four.COLUMNS_MULTIPLE_OF == 0


@pytest.mark.parametrize("shape", [(128, 128), (512, 128), (128, 512), (256, 256)])
def test_pytorch_packs_and_unpacks_our_weights_without_loss(shape: tuple[int, int]) -> None:
    from torch.sparse import _semi_structured_conversions as conversions

    torch.manual_seed(0)
    weight = torch.randn(shape)
    weight = (weight * two_four.two_four_mask(weight)).half()
    weight[0, :8] = 0  # fine-tuning or fp16 rounding can leave more than 2 zeros in a group
    packed, meta = conversions.sparse_semi_structured_from_dense_cutlass(weight)
    assert packed.numel() == weight.numel() // 2
    assert torch.equal(conversions.sparse_semi_structured_to_dense_cutlass(packed, meta), weight)


@pytest.mark.parametrize("epochs", [0, 1])
def test_prune_gives_an_fp16_model_with_half_the_weights(
    model: nn.Module, loaders: dict, forda: TimeSeriesDataset, without_compressing: None, epochs: int
) -> None:
    before = copy.deepcopy(model.state_dict())

    result = two_four.prune(model, 0.5, loaders["train"], loaders["val"], epochs)

    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert result.precision == "fp16"
    assert {p.dtype for p in result.model.parameters()} == {torch.float16}
    assert result.actual_sparsity == pytest.approx(0.5, abs=1e-3)
    assert result.nonzero_params <= count_params(model, only_prunable=True) // 2
    for layer in prunable_linears(result.model).values():
        assert (zeros_per_group(layer.weight) >= 2).all()
    logits = result.model(torch.from_numpy(forda.X_test[:4]).half())
    assert logits.shape == (4, forda.n_classes) and logits.isfinite().all()


@pytest.mark.parametrize("sparsity", [0.0, 0.75, 0.9])
def test_only_half_is_accepted(model: nn.Module, sparsity: float) -> None:
    with pytest.raises(ValueError, match="sparsity must be one of"):
        two_four.prune(model, sparsity, None, None, 0)


def test_unsupported_computer_fails_before_the_finetuning(model: nn.Module) -> None:
    if not unsupported():
        pytest.skip("this computer supports 2:4")
    with pytest.raises(RuntimeError, match="2:4"):
        two_four.prune(model, 0.5, None, None, 1)  # the loaders would fail if it got further


def test_fp16_reference_is_the_unpruned_model(model: nn.Module, forda: TimeSeriesDataset) -> None:
    dense = no_pruning.prune(model, 0.0, None, None, 0)
    half = no_pruning.prune_fp16(model, 0.0, None, None, 0)

    assert half.precision == "fp16" and half.nonzero_params == dense.nonzero_params
    assert next(model.parameters()).dtype == torch.float32  # the original stays fp32
    x = torch.from_numpy(forda.X_test[:8])
    with torch.no_grad():
        assert torch.allclose(half.model(x.half()).float(), model(x), atol=0.05)


@needs_two_four
@pytest.mark.parametrize("batch_shape", [(1,), (32,), (3, 32)])  # (3, 32): batch x patches
@pytest.mark.parametrize("out_features, in_features", [(128, 128), (512, 128), (128, 512)])
def test_compressed_layer_matches_the_layer_with_zeros(
    batch_shape: tuple[int, ...], out_features: int, in_features: int
) -> None:
    torch.manual_seed(0)
    layer = nn.Linear(in_features, out_features).cuda().requires_grad_(False)
    layer.weight.mul_(two_four.two_four_mask(layer.weight))
    layer.half()
    x = torch.randn(*batch_shape, in_features, device="cuda").half()
    with torch.no_grad():
        expected = layer(x)
        out = two_four.compress_linear(layer)(x)
    assert type(layer.weight.data).__name__ == "SparseSemiStructuredTensorCUTLASS"
    assert out.shape == expected.shape
    assert torch.allclose(out, expected, atol=1e-2, rtol=1e-2)


@needs_two_four
def test_compressed_model_matches_and_counts_half_the_flops(
    model: nn.Module, loaders: dict, forda: TimeSeriesDataset
) -> None:
    zeros = two_four.prune_to_fp16(model.cuda(), loaders["train"], loaders["val"], 1)
    x = torch.from_numpy(forda.X_test[:32]).cuda().half()
    with torch.no_grad():
        expected, flops = zeros(x), count_flops(zeros, x[:1])
        compressed = two_four.compress(zeros)
        out = compressed(x)
        assert torch.allclose(out.float(), expected.float(), atol=0.05, rtol=0.02)
        assert count_flops(compressed, x[:1]) == flops

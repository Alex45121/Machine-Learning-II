"""SNACK method tests. Skipped without a CUDA GPU or the compiled SNACK kernel.

    python -m pytest tests/test_snack.py
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.utils.prune as tprune

if not torch.cuda.is_available():
    pytest.skip("SNACK needs a CUDA GPU", allow_module_level=True)

from src.methods import masking, snack  # noqa: E402

try:
    snack._snack_class()
except ImportError as e:
    pytest.skip(f"SNACK not installed: {e}", allow_module_level=True)


@pytest.mark.parametrize("batch_shape", [(1,), (32,), (8, 16)])  # (8, 16): batch x patches
@pytest.mark.parametrize("hook", [True, False])
def test_linear_to_snack_matches_masked_layer(batch_shape, hook):
    torch.manual_seed(0)
    layer = nn.Linear(256, 128).cuda()
    tprune.l1_unstructured(layer, "weight", amount=0.9)
    if not hook:
        tprune.remove(layer, "weight")  # plain nn.Linear with zeros
    s = snack.linear_to_snack(layer)
    x = torch.randn(*batch_shape, 256, device="cuda")
    with torch.no_grad():
        ref, out = layer(x), s(x)
    assert out.shape == ref.shape
    assert torch.allclose(ref, out, rtol=1e-4, atol=1e-4), (ref - out).abs().max()
    assert int(torch.count_nonzero(s.values)) == int(torch.count_nonzero(layer.weight))


def test_layer_without_weights_gives_its_bias():
    layer = nn.Linear(256, 128).cuda()
    nn.init.zeros_(layer.weight)  # what global masking can do to a whole layer
    s = snack.linear_to_snack(layer)
    x = torch.randn(8, 16, 256, device="cuda")
    with torch.no_grad():
        assert torch.equal(s(x), layer(x))
    assert int(torch.count_nonzero(s.values)) == 0


def test_snack_model_matches_masked_model(model, loaders):
    masked = masking.prune(model.cuda(), 0.9, loaders["train"], loaders["val"], finetune_epochs=0)
    snacked = snack.from_masked(masked.model)
    x, _ = next(iter(loaders["test"]))
    x = x.cuda()
    with torch.no_grad():
        ref, out = masked.model(x), snacked.model(x)
    assert out.shape == ref.shape
    assert torch.allclose(ref, out, rtol=1e-4, atol=1e-4), (ref - out).abs().max()
    assert snacked.nonzero_params == masked.nonzero_params
    assert snacked.actual_sparsity == masked.actual_sparsity
    assert masking.masked_layers(masked.model), "from_masked must not remove the masks"

"""Step 4 (Alexander): install SNACK and check one layer against a masked layer.

    python checks/step4_snack.py --who alexander --snack-repo ../snack-snn

Two answers to bring on Thursday:
  - does compiling the CUDA kernel work on your OS? (write down the exact error if not)
  - does a SNACK layer built from a masked weight (via `dense_weight`) give
    the same output as the masked dense layer?
"""
import os
import sys

from _common import base_parser, run_check

# Path to your clone of https://github.com/JafarBadour/snack-snn
SNACK_REPO = os.environ.get("SNACK_REPO", "../snack-snn")


def check() -> dict:
    import torch
    import torch.nn as nn

    # 1: import SNACK. If the kernel was not compiled, this raises and
    #    run_check() saves the error for the session.
    sys.path.insert(0, os.path.abspath(SNACK_REPO))
    import sparse_tensor_multiply  # noqa: F401  (the compiled CUDA kernel)
    from DST.layers.Snack import Snack
    from DST.initializers.uniform_initializer import UniformInitializer

    assert torch.cuda.is_available(), "torch sees no CUDA GPU"
    torch.manual_seed(0)
    dev = "cuda"
    n_in, n_out, sparsity = 1024, 1024, 0.9

    # 2: weight, mask that keeps the 10% largest weights, masked = weight * mask
    weight = torch.randn(n_out, n_in, device=dev)
    k = int(weight.numel() * sparsity)
    threshold = weight.abs().flatten().kthvalue(k).values
    mask = (weight.abs() > threshold).float()
    masked = weight * mask
    bias = torch.randn(n_out, device=dev)

    # 3: SNACK layer from the masked weight. Gotchas found in Snack.py:
    #    - it wants (in, out), the transpose of nn.Linear's (out, in) weight;
    #    - an initializer class must be passed even with dense_weight;
    #    - the bias is random, not copied, so copy it by hand;
    #    - indices are recast to uint16 on every forward; do it once here.
    layer = Snack(n_in, n_out, sparsity=sparsity, dense_weight=masked.t().contiguous(),
                  initializer=UniformInitializer, device=dev)
    with torch.no_grad():
        layer.bias.copy_(bias)
    layer.indices_a = nn.Parameter(layer.indices_a.to(torch.uint16), requires_grad=False)
    layer.indices_b = nn.Parameter(layer.indices_b.to(torch.uint16), requires_grad=False)

    # 4: same input through the masked dense layer and through SNACK
    results = {}
    for bs in (1, 32, 256):
        x = torch.randn(bs, n_in, device=dev)
        with torch.no_grad():
            ref = nn.functional.linear(x, masked, bias)
            out = layer(x)
        results[bs] = {
            "max_abs_diff": (ref - out).abs().max().item(),
            "match": torch.allclose(ref, out, rtol=1e-4, atol=1e-4),
        }

    return {
        "kernel_compiled": True,
        "outputs_match": all(r["match"] for r in results.values()),
        "max_abs_diff": max(r["max_abs_diff"] for r in results.values()),
        "per_batch_size": results,
        "layer": f"{n_in}x{n_out}, sparsity {sparsity}, nnz {layer.values.numel()}",
    }


if __name__ == "__main__":
    parser = base_parser(__doc__)
    parser.add_argument("--snack-repo", default=SNACK_REPO, help="path to the snack-snn clone")
    args = parser.parse_args()
    SNACK_REPO = args.snack_repo
    run_check(args.who, "step4_snack", check)

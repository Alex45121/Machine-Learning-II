"""Step 3 (Airidas): does 2:4 sparsity run on this laptop, and is it faster?

    python checks/step3_semi_structured_24.py --who airidas

Goal: time one fp16 nn.Linear before and after `to_sparse_semi_structured`.
Two answers to bring on Thursday:
  - does it run at all?   (error message if not)
  - is it faster?          (dense ms, sparse ms, speedup)

Reference: PyTorch tutorial "Accelerating BERT with semi-structured (2:4) sparsity"
           https://pytorch.org/tutorials/advanced/semi_structured_sparse.html
"""
from _common import base_parser, run_check


def check() -> dict:
    import torch

    assert torch.cuda.is_available(), "needs a CUDA GPU"

    # TODO 1: build an fp16 nn.Linear on the GPU (try a big one, e.g. 10240 x 3072,
    #         small layers often show no speedup) and an fp16 input batch.

    # TODO 2: apply a 2:4 mask to the weight (2 of every 4 consecutive values = 0).
    #         Tip: the tutorial shows one; torch.Tensor([0, 0, 1, 1]).tile(...) works.

    # TODO 3: time the dense (masked) layer. Warm up first, and use
    #         torch.cuda.synchronize() or torch.utils.benchmark.Timer,
    #         otherwise you measure kernel launches, not compute.

    # TODO 4: replace the weight with to_sparse_semi_structured(...) and time again.

    # TODO 5: check the outputs match (torch.allclose with a loose fp16 tolerance).

    return {
        "layer_shape": None,   # TODO
        "dense_ms": None,      # TODO
        "sparse_ms": None,     # TODO
        "speedup": None,       # TODO dense_ms / sparse_ms
        "outputs_match": None, # TODO
    }


if __name__ == "__main__":
    args = base_parser(__doc__).parse_args()
    run_check(args.who, "step3_2to4", check)

"""Step 4 (Alexander): install SNACK and check one layer against a masked layer.

    python checks/step4_snack.py --who alexander

Two answers to bring on Thursday:
  - does compiling the CUDA kernel work on your OS? (write down the exact error if not)
  - does a SNACK layer built from a masked weight (via `dense_weight`) give
    the same output as the masked dense layer?

TODO before you start: add SNACK's repo link and install steps to the README
("Method-specific installs") once you have it working, so others can repeat it.
"""
from _common import base_parser, run_check


def check() -> dict:
    import torch

    # TODO 1: import SNACK. If the import or kernel build fails, let it raise:
    #         run_check() saves the error so you can bring it to the session.

    # TODO 2: make a weight matrix and a sparsity mask; masked = weight * mask.

    # TODO 3: build a SNACK layer from the masked weight through `dense_weight`.

    # TODO 4: run the same input through nn.functional.linear(x, masked)
    #         and through the SNACK layer; compare with torch.allclose.

    return {
        "kernel_compiled": None,  # TODO
        "outputs_match": None,    # TODO
        "max_abs_diff": None,     # TODO
    }


if __name__ == "__main__":
    args = base_parser(__doc__).parse_args()
    run_check(args.who, "step4_snack", check)

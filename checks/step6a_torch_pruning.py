"""Step 6a (Luka): install Torch-Pruning and remove one layer's channels from a small model.

    pip install torch-pruning
    python checks/step6a_torch_pruning.py --who luka

Docs: https://github.com/VainF/Torch-Pruning
"""
from _common import base_parser, run_check


def check() -> dict:
    import torch
    import torch.nn as nn

    # A tiny stand-in model for time series (batch, channels, length).
    # Replace it if you want, it only needs to be small.
    model = nn.Sequential(
        nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(),
        nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        nn.Linear(32, 5),
    )
    example = torch.randn(1, 1, 128)

    # TODO 1: count parameters before.
    # TODO 2: use torch_pruning's DependencyGraph to remove some output channels
    #         of one conv layer (the next layer must shrink with it automatically).
    # TODO 3: count parameters after and check the model still runs on `example`.

    return {
        "params_before": None,  # TODO
        "params_after": None,   # TODO
        "still_runs": None,     # TODO
    }


if __name__ == "__main__":
    args = base_parser(__doc__).parse_args()
    run_check(args.who, "step6a_torch_pruning", check)

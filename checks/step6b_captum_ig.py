"""Step 6b (Emma): run Integrated Gradients (Captum) on a tiny model with random time series.

    pip install captum
    python checks/step6b_captum_ig.py --who emma

Docs: https://captum.ai/docs/algorithms#integrated-gradients
"""
from _common import base_parser, run_check


def check() -> dict:
    import torch
    import torch.nn as nn

    torch.manual_seed(0)
    # Tiny stand-in classifier over (batch, channels, length) time series.
    model = nn.Sequential(
        nn.Conv1d(1, 8, 5, padding=2), nn.ReLU(),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(8, 3),
    ).eval()
    x = torch.randn(4, 1, 128)

    # TODO 1: from captum.attr import IntegratedGradients; attribute x for some target class.
    # TODO 2: check attribution shape == x.shape.
    # TODO 3: check completeness: attributions sum ~= f(x) - f(baseline)
    #         (Captum can return the convergence delta for this).

    return {
        "attr_shape": None,  # TODO
        "max_delta": None,   # TODO
    }


if __name__ == "__main__":
    args = base_parser(__doc__).parse_args()
    run_check(args.who, "step6b_captum_ig", check)

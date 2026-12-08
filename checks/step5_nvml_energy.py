"""Step 5 (Nikita, on the timing laptop): can NVML report power and energy?

    python checks/step5_nvml_energy.py --who nikita

Quick manual check first:
    nvidia-smi --query-gpu=power.draw --format=csv
If that says "[Not Supported]", note it: then we need a fallback for January
(e.g. timing only, or an external meter).

Install: pip install nvidia-ml-py   (imported as `pynvml`)
"""
from _common import base_parser, run_check


def check() -> dict:
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)

    # TODO 1: read power with pynvml.nvmlDeviceGetPowerUsage(handle)  (milliwatts).
    #         Wrap in try/except pynvml.NVMLError and record "Not Supported".

    # TODO 2: read the energy counter with
    #         pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)  (millijoules).
    #         Many laptop GPUs don't support it; record that too.

    # TODO 3 (if energy works): read it, run some GPU work for a few seconds
    #         (e.g. big matmuls in a loop), read it again. Does the difference
    #         look plausible (joules ~ watts x seconds)?

    pynvml.nvmlShutdown()
    return {
        "power_w": None,          # TODO, or "Not Supported"
        "energy_counter": None,   # TODO, or "Not Supported"
        "energy_delta_j": None,   # TODO
    }


if __name__ == "__main__":
    args = base_parser(__doc__).parse_args()
    run_check(args.who, "step5_nvml", check)

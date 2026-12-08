"""Step 1 (everyone): record this laptop's GPU, VRAM, driver and OS.

    python checks/step1_gpu_info.py --who <your-name>

2:4 semi-structured sparsity needs compute capability >= 8.0
(RTX 30-series / A100 or newer).
"""
import shutil
import subprocess

from _common import base_parser, run_check


def query_nvidia_smi() -> dict:
    if shutil.which("nvidia-smi") is None:
        return {"nvidia_smi": "not found (no NVIDIA driver / GPU?)"}
    fields = "name,memory.total,driver_version,compute_cap"
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        # Older drivers don't know compute_cap; retry without it.
        fields = "name,memory.total,driver_version"
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
            capture_output=True, text=True,
        )
    gpus = [dict(zip(fields.split(","), (v.strip() for v in line.split(","))))
            for line in out.stdout.strip().splitlines()]
    return {"nvidia_smi": gpus or out.stderr.strip()}


def check() -> dict:
    data = query_nvidia_smi()
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            data["supports_2_4"] = major >= 8
        else:
            data["supports_2_4"] = False
            data["why"] = "torch.cuda.is_available() is False (CPU-only torch or no GPU)"
    except ImportError:
        data["supports_2_4"] = None
        data["why"] = "torch not installed"
    return data


if __name__ == "__main__":
    args = base_parser(__doc__).parse_args()
    run_check(args.who, "step1_gpu", check)

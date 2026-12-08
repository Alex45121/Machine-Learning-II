"""Shared helpers for the pre-session checks.

Every check script should:
  1. take `--who <your-name>` so results don't overwrite each other,
  2. call `save_result(...)` at the end, even if the check FAILED.
     A failed check is a useful result to bring to the session.
"""
import argparse
import json
import platform
import sys
import traceback
from datetime import datetime
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "checks"


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--who", required=True, help="your first name, e.g. nikita")
    return p


def env_info() -> dict:
    """Software environment, stored with every result."""
    info = {
        "os": f"{platform.system()} {platform.release()}",
        "python": sys.version.split()[0],
        "time": datetime.now().isoformat(timespec="seconds"),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["compute_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
    except ImportError:
        info["torch"] = None
    return info


def save_result(who: str, step: str, ok: bool, data: dict, notes: str = "") -> Path:
    """Write results/checks/<who>_<step>.json and print it."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {"who": who, "step": step, "ok": ok, "env": env_info(), "data": data, "notes": notes}
    path = RESULTS_DIR / f"{who.lower()}_{step}.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\nSaved to {path}")
    return path


def run_check(who: str, step: str, fn) -> None:
    """Run `fn() -> dict`; save the result whether it succeeds or crashes."""
    try:
        data = fn()
        save_result(who, step, ok=True, data=data)
    except Exception as e:  # noqa: BLE001 - we want to record every failure
        save_result(who, step, ok=False, data={"error": repr(e), "traceback": traceback.format_exc()})
        sys.exit(1)

"""Quick laptop check for the ML II pruning project.

Run:  python check_laptop.py
Needs: torch (CUDA build), and optionally pynvml (pip install nvidia-ml-py).
Prints: GPU info, whether 2:4 sparsity works and is faster, and whether
NVML reports power and energy. Paste the output in the group chat.
"""
import platform
import time

import torch


def header(title):
    print(f"\n=== {title} ===")


# ---------------------------------------------------------------- 1. GPU info
header("1. GPU")
print("OS:", platform.system(), platform.release())
print("PyTorch:", torch.__version__, "| CUDA build:", torch.version.cuda)
if not torch.cuda.is_available():
    print("No CUDA GPU found. Stop here.")
    raise SystemExit
dev = torch.device("cuda")
props = torch.cuda.get_device_properties(dev)
cc = (props.major, props.minor)
print("GPU:", props.name)
print(f"VRAM: {props.total_memory / 1024**3:.1f} GB")
print(f"Compute capability: {cc[0]}.{cc[1]}",
      "(2:4 supported)" if cc >= (8, 0) else "(NO 2:4 support, needs 8.0+)")


# ------------------------------------------------------- 3. 2:4 sparsity test
def time_fn(fn, warmup=50, runs=200):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]  # median in ms


header("3. 2:4 sparsity")


def test_24(force_cutlass):
    from torch.sparse import SparseSemiStructuredTensor, to_sparse_semi_structured
    SparseSemiStructuredTensor._FORCE_CUTLASS = force_cutlass
    name = "CUTLASS" if force_cutlass else "cuSPARSELt (default)"
    print(f"-- backend: {name}")
    for width, batch in [(256, 1), (256, 256), (1024, 1), (1024, 256), (4096, 256)]:
        lin = torch.nn.Linear(width, width, bias=False).half().to(dev).eval()
        # make the weight 2:4 sparse: zero the 2 smallest of every 4
        w = lin.weight.detach()
        groups = w.abs().reshape(-1, 4)
        idx = groups.argsort(dim=1)[:, :2]
        mask = torch.ones_like(groups, dtype=torch.bool)
        mask.scatter_(1, idx, False)
        lin.weight.data = (w.reshape(-1, 4) * mask).reshape_as(w)
        x = torch.randn(batch, width, dtype=torch.half, device=dev)
        with torch.inference_mode():
            dense_out = lin(x)
            t_dense = time_fn(lambda: lin(x))
            lin.weight = torch.nn.Parameter(
                to_sparse_semi_structured(lin.weight), requires_grad=False)
            sparse_out = lin(x)
            t_sparse = time_fn(lambda: lin(x))
        same = torch.allclose(dense_out, sparse_out, atol=1e-2, rtol=1e-2)
        print(f"   width {width:5d}, batch {batch:4d}: dense {t_dense:.4f} ms, "
              f"2:4 {t_sparse:.4f} ms, speedup {t_dense / t_sparse:.2f}x, "
              f"same output: {same}")


if cc < (8, 0):
    print("Skipped: GPU too old for 2:4.")
else:
    for force_cutlass in (False, True):
        try:
            test_24(force_cutlass)
        except Exception as e:  # noqa: BLE001
            print("   failed:", type(e).__name__, e)


# ---------------------------------------------------- 5. NVML power / energy
header("5. NVML power and energy")
try:
    import pynvml
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
    try:
        print(f"Power now: {pynvml.nvmlDeviceGetPowerUsage(h) / 1000:.1f} W")
    except pynvml.NVMLError as e:
        print("Power reading: NOT SUPPORTED", e)
    try:
        a = torch.randn(4096, 4096, device=dev)
        torch.cuda.synchronize()
        e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
        t0 = time.time()
        while time.time() - t0 < 3:
            a = a @ a
            a = a / a.norm()
            torch.cuda.synchronize()  # wait, so the time below is real
        t1 = time.time()
        e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
        joules = (e1 - e0) / 1000
        print(f"Energy counter works: {joules:.1f} J over {t1 - t0:.1f} s "
              f"= {joules / (t1 - t0):.0f} W average under load")
    except pynvml.NVMLError as e:
        print("Energy counter: NOT SUPPORTED (fallback: sample power)", e)
    try:
        print("Temperature:", pynvml.nvmlDeviceGetTemperature(
            h, pynvml.NVML_TEMPERATURE_GPU), "C")
        print("SM clock:", pynvml.nvmlDeviceGetClockInfo(
            h, pynvml.NVML_CLOCK_SM), "MHz")
    except pynvml.NVMLError as e:
        print("Temperature/clock: NOT SUPPORTED", e)
    pynvml.nvmlShutdown()
except ImportError:
    print("pynvml not installed: pip install nvidia-ml-py")
except Exception as e:  # noqa: BLE001
    print("NVML failed:", type(e).__name__, e)

print("\nDone. Paste everything above in the group chat.")

"""Time single SNACK and 2:4 layers against dense ones, for widths 128 to 4096 (task 12).

    python -m src.width_sweep                     # about 10 minutes on a laptop GPU
    python -m src.width_sweep --widths 128 1024 --rows 32
    python -m src.run --preset run1               # runs this after the methods

Every layer is square (width -> width), random and without training: this is only about
speed. Each sparse layer is compared with a dense layer in the same precision: SNACK with
fp32, 2:4 with fp16. `rows` is the number of vectors the layer multiplies at once. In the
patch Transformer on FordA that is batch size x 32 patches, so 32 rows is one series and
8192 rows is batch size 256.

Writes, in results/raw/width_sweep/:
    width_sweep.csv   one row per layer, width and number of rows
    summary.md        the speedups as a table

Measurements that are already in the CSV are skipped. Each row also has the largest error of
the sparse output relative to the same layer with its zeros stored: a wrong layer can be fast.
"""

from __future__ import annotations

import argparse
import csv
import gc
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

from src.interface import RAW_RESULTS_DIR
from src.measure import measure
from src.methods import snack, two_four

WIDTHS: tuple[int, ...] = (128, 256, 512, 1024, 2048, 4096)
ROWS: tuple[int, ...] = (1, 32, 256, 8192)
MAX_RELATIVE_ERROR: dict[str, float] = {"fp32": 1e-3, "fp16": 2e-2}
COLUMNS: tuple[str, ...] = (
    "layer",
    "width",
    "rows",
    "sparsity",
    "precision",
    "latency_ms_median",
    "latency_ms_iqr",
    "speedup",
    "relative_error",
    "energy_j_per_row",
    "flops_per_row",
    "gpu_clock_mhz",
    "gpu_temp_c",
    "timestamp",
    "git_commit",
)


@dataclass(frozen=True)
class Variant:
    """One kind of layer. `convert` turns a dense layer with zeros into the sparse one."""

    name: str
    sparsity: float
    precision: str
    dense: str | None  # name of the dense variant it is compared with
    convert: Callable[[nn.Linear], nn.Module] | None = None


VARIANTS: tuple[Variant, ...] = (
    Variant("dense_fp32", 0.0, "fp32", None),
    Variant("snack_0.5", 0.5, "fp32", "dense_fp32", snack.linear_to_snack),
    Variant("snack_0.75", 0.75, "fp32", "dense_fp32", snack.linear_to_snack),
    Variant("snack_0.9", 0.9, "fp32", "dense_fp32", snack.linear_to_snack),
    Variant("dense_fp16", 0.0, "fp16", None),
    Variant("two_four", 0.5, "fp16", "dense_fp16", two_four.compress_linear),
)
DTYPES: dict[str, torch.dtype] = {"fp32": torch.float32, "fp16": torch.float16}


def sweep(
    out_dir: Path,
    device: torch.device,
    git_commit: str,
    log: Callable[[str], None] = print,
    widths: tuple[int, ...] = WIDTHS,
    rows: tuple[int, ...] = ROWS,
    variants: tuple[Variant, ...] = VARIANTS,
) -> list[str]:
    """Measure everything that is not in the CSV yet. Returns what failed, as text."""
    csv_path = Path(out_dir) / "width_sweep.csv"
    done = {key(r): r for r in read_rows(csv_path)}
    failed = []
    for width in widths:
        for variant in variants:
            todo = [n for n in rows if (variant.name, width, n) not in done]
            if not todo:
                continue
            try:
                zeros, layer = build(variant, width, device)
            except Exception as e:  # noqa: BLE001  e.g. no SNACK: the other layers still run
                log(f"width sweep FAILED {variant.name} width {width}: {type(e).__name__}: {e}")
                failed.append(f"{variant.name} width {width}")
                continue
            for n in todo:
                name = f"{variant.name} width {width} rows {n}"
                try:
                    row = measure_layer(variant, zeros, layer, width, n, device, done, git_commit)
                except Exception as e:  # noqa: BLE001  e.g. out of memory for one size
                    log(f"width sweep FAILED {name}: {type(e).__name__}: {e}")
                    failed.append(name)
                    continue
                append(csv_path, row)
                done[key(row)] = row
                speedup = f", {row['speedup']:.2f}x" if row["speedup"] else ""
                log(f"width sweep: {name}: {row['latency_ms_median']:.3f} ms{speedup}")
            del zeros, layer
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if done:
        table = summary_table(list(done.values()))
        (Path(out_dir) / "summary.md").write_text(table, encoding="utf-8")
        log("\n" + table)
    return failed


def build(variant: Variant, width: int, device: torch.device) -> tuple[nn.Linear, nn.Module]:
    """(the layer with its zeros stored, the layer to time). The same object if dense."""
    torch.manual_seed(width)  # every variant of a width starts from the same weights
    dense = nn.Linear(width, width).to(device).eval().requires_grad_(False)
    if variant.convert is None:
        dense.to(DTYPES[variant.precision])
        return dense, dense
    weight = dense.weight
    if variant.name == "two_four":
        two_four.check_supported()
        weight.mul_(two_four.two_four_mask(weight))
    else:
        smallest = weight.abs().flatten().argsort()[: int(variant.sparsity * weight.numel())]
        weight.view(-1)[smallest] = 0
    dense.to(DTYPES[variant.precision])
    copy = nn.Linear(width, width, device=device, dtype=DTYPES[variant.precision])
    copy.load_state_dict(dense.state_dict())
    return dense, variant.convert(copy.requires_grad_(False)).eval()


def measure_layer(
    variant: Variant,
    zeros: nn.Linear,
    layer: nn.Module,
    width: int,
    rows: int,
    device: torch.device,
    done: dict[tuple, dict[str, object]],
    git_commit: str,
) -> dict[str, object]:
    """Check the output of `layer` and time it. Raises if the output is wrong."""
    generator = torch.Generator(device).manual_seed(rows)
    x = torch.randn(rows, width, device=device, generator=generator).to(DTYPES[variant.precision])
    with torch.no_grad():
        expected = zeros(x).float()
        error = ((layer(x).float() - expected).norm() / expected.norm()).item()
    if not error <= MAX_RELATIVE_ERROR[variant.precision]:  # also catches nan
        raise RuntimeError(f"the output is wrong: relative error {error:.2g}")
    measured = measure(layer, x, device)
    reference = done.get((variant.dense, width, rows))
    latency = measured["latency_ms_median"]
    return {
        "layer": variant.name,
        "width": width,
        "rows": rows,
        "sparsity": variant.sparsity,
        "precision": variant.precision,
        "latency_ms_median": latency,
        "latency_ms_iqr": measured["latency_ms_iqr"],
        "speedup": float(reference["latency_ms_median"]) / latency if reference else None,
        "relative_error": error,
        "energy_j_per_row": measured["energy_j_per_inference"],
        "flops_per_row": measured["flops"],
        "gpu_clock_mhz": measured["gpu_clock_mhz"],
        "gpu_temp_c": measured["gpu_temp_c"],
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit,
    }


def key(row: dict[str, object]) -> tuple[str, int, int]:
    return str(row["layer"]), int(row["width"]), int(row["rows"])


def read_rows(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def append(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def summary_table(rows: list[dict[str, object]]) -> str:
    """Speedup of every sparse layer, one line per layer and number of rows, as markdown."""
    speedups = {key(r): float(r["speedup"]) for r in rows if r["speedup"]}
    widths = sorted({k[1] for k in speedups})
    lines = [
        "# Width sweep: speedup of one layer",
        "",
        "Dense latency / sparse latency, both in the same precision. Above 1 the sparse layer is"
        " faster. Columns are layer widths.",
        "",
        "| layer | rows | " + " | ".join(str(w) for w in widths) + " |",
        "|---|---|" + "---|" * len(widths),
    ]
    for name, n in sorted({(k[0], k[2]) for k in speedups}):
        cells = [speedups.get((name, w, n)) for w in widths]
        text = " | ".join("" if c is None else f"{c:.2f}" for c in cells)
        lines.append(f"| {name} | {n} | {text} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    from src.run import git_commit

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--widths", type=int, nargs="+", default=WIDTHS)
    p.add_argument("--rows", type=int, nargs="+", default=ROWS)
    p.add_argument("--out", default=str(RAW_RESULTS_DIR / "width_sweep"))
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("The width sweep needs a CUDA GPU.")
    failed = sweep(
        Path(args.out),
        torch.device("cuda"),
        git_commit(),
        widths=tuple(args.widths),
        rows=tuple(args.rows),
    )
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()

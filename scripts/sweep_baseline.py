"""Small hyperparameter sweep for the unpruned baseline. Picks the setting by validation accuracy.

    python scripts/sweep_baseline.py                       # FordA Transformer, 8 runs, about 10 min on a laptop GPU
    python scripts/sweep_baseline.py --quick               # smoke test, CPU is fine
    python scripts/sweep_baseline.py --lrs 1e-3 --dropouts 0.1 0.2

Default grid: lr {1e-3, 3e-4} x patch length {8, 16} x dropout {0.1, 0.0}.
Every run uses the same seed and the same validation split, so only the setting changes.

Writes
    results/sweep/<run>.json                    one file per run (same format as src/train.py)
    results/sweep/<dataset>_<model>_summary.md  table of all runs, best validation accuracy first
    checkpoints/sweep/<run>.pt                  gitignored

A run whose JSON already exists is not repeated (use --rerun to force), so an
interrupted sweep continues where it stopped.

Choose by the val column only. The test column is there for the report, not for choosing:
choosing by test accuracy would make the test score optimistic.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import DATASETS, DEFAULT_DATA_DIR  # noqa: E402
from src.train import parse_args as train_args  # noqa: E402
from src.train import train  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="FordA", choices=DATASETS)
    p.add_argument("--model", default="transformer", choices=["transformer", "mlp"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lrs", type=float, nargs="+", default=[1e-3, 3e-4])
    p.add_argument("--patch-lens", type=int, nargs="+", default=[8, 16])
    p.add_argument("--dropouts", type=float, nargs="+", default=[0.1, 0.0])
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--device", default="auto")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--rerun", action="store_true", help="repeat runs that already have a JSON")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--results-dir", default=str(ROOT / "results" / "sweep"))
    p.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints" / "sweep"))
    return p.parse_args(argv)


def run_name(dataset: str, model: str, lr: float, patch: int, dropout: float, seed: int) -> str:
    return f"{dataset}_{model}_lr{lr:g}_p{patch}_d{dropout:g}_seed{seed}"


def summary_table(rows: list[dict]) -> str:
    rows = sorted(rows, key=lambda r: r["val_acc"], reverse=True)
    lines = [
        "| rank | lr | patch | dropout | val acc | test acc | best epoch | epochs run | final train loss | seconds |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(rows, 1):
        lines.append(
            f"| {i} | {r['train_args']['lr']:g} | {r['config']['patch_len']} | {r['config']['dropout']:g} "
            f"| {r['val_acc']:.4f} | {r['test_acc']:.4f} | {r['best_epoch']} | {r['epochs_run']} "
            f"| {r['history'][-1]['train_loss']:.3f} | {r['train_seconds']} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> list[dict]:
    a = parse_args(argv)
    results_dir = Path(a.results_dir)
    rows = []
    for lr, patch, dropout in itertools.product(a.lrs, a.patch_lens, a.dropouts):
        name = run_name(a.dataset, a.model, lr, patch, dropout, a.seed)
        out = results_dir / (name + ("_quick" if a.quick else "") + ".json")
        if out.exists() and not a.rerun:
            print(f"skip {name}: already done")
            rows.append(json.loads(out.read_text()))
            continue
        print(f"\n=== {name} ===")
        argv_train = [
            "--dataset", a.dataset, "--model", a.model, "--seed", str(a.seed),
            "--lr", str(lr), "--patch-len", str(patch), "--dropout", str(dropout),
            "--width", str(a.width), "--epochs", str(a.epochs), "--device", a.device,
            "--data-dir", a.data_dir, "--results-dir", str(results_dir),
            "--checkpoint-dir", a.checkpoint_dir, "--name", name,
        ]
        if a.quick:
            argv_train.append("--quick")
        rows.append(train(train_args(argv_train)))

    table = summary_table(rows)
    header = (
        f"# Sweep: {a.dataset} {a.model}, seed {a.seed}\n\n"
        "Ranked by validation accuracy. Choose by val only; test is reported, not used for choosing.\n\n"
    )
    summary = results_dir / f"{a.dataset}_{a.model}_summary{'_quick' if a.quick else ''}.md"
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(header + table + "\n")
    print("\n" + table + f"\n\n-> {summary}")
    return rows


if __name__ == "__main__":
    main()

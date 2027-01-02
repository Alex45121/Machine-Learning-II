"""Run the experiments: dataset x model x seed x method x sparsity, one row per batch size.

    python -m src.run --quick                  # CPU smoke test, a few minutes
    python -m src.run --preset run1            # pilot: FordA, all methods and sparsities, seed 0
    python -m src.run --preset run2            # all datasets, sparsities and seeds
    python -m src.run --methods masking snack --sparsities 0.9 --seeds 0 1

Rows go to results/raw/, or results/quick/ for --quick and CPU runs (or --out), with a
log file run_<time>.log next to them. Combinations already in the CSV are skipped, so an
interrupted run is resumed by starting it again. The pruned models that other methods
derive from are saved in models/ in the same folder. With --save-models (always on in the
presets) every pruned model is also saved as a dense fp32 copy in dense_models/, and with
--explain (also on in the presets) src/explain.py explains them at the end, with its rows
in explain/ in the same folder. With --push-results (on in the presets) the CSVs and logs
are committed to a branch results/<preset>-<date> and pushed at the very end. Rules:
docs/interface.md.
"""

from __future__ import annotations

import argparse
import csv
import logging
import subprocess
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.sparse import SparseSemiStructuredTensor

from src.data import DATASETS, TimeSeriesDataset, load_dataset, make_dataloaders, quick_subset
from src.interface import (
    CHECKPOINT_DIR,
    FINETUNE_EPOCHS,
    QUICK_RESULTS_DIR,
    RAW_RESULTS_DIR,
    TARGET_SPARSITIES,
    PrunedResult,
    PruneMethod,
    append_row,
    checkpoint_name,
    checkpoint_paths,
    results_path,
)
from src.measure import measure
from src.methods import layers, masking, neurons, no_pruning, snack
from src.models import MODEL_KINDS, load_checkpoint
from src.results_branch import push_results
from src.train import evaluate, pick_device, set_seed, train
from src.train import parse_args as train_args

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Method:
    """A pruning method in the registry.

    A method with `derived_from` does not prune itself: `derive` converts the pruned model
    of that method (same dataset, model, seed and sparsity), so both have the same weights.
    """

    prune: PruneMethod
    needs_gpu: bool = False
    derived_from: str | None = None
    derive: Callable[[nn.Module], PrunedResult] | None = None


# A method that others derive from must come before them.
METHODS: dict[str, Method] = {
    "no_pruning": Method(no_pruning.prune),
    "masking": Method(masking.prune),
    "snack": Method(snack.prune, needs_gpu=True, derived_from="masking", derive=snack.from_masked),
    "neurons": Method(neurons.prune),
    "layers": Method(layers.prune),
}
REFERENCE = "no_pruning"  # always run, at sparsity 0

DEFAULTS: dict[str, tuple | bool | None] = {
    "datasets": ("FordA",),
    "models": MODEL_KINDS,
    "methods": tuple(METHODS),
    "sparsities": TARGET_SPARSITIES,
    "seeds": None,  # every seed with a checkpoint
    "save_models": False,
    "explain": False,
    "push_results": False,
}
PRESETS: dict[str, dict[str, tuple | bool]] = {
    "run1": {"seeds": (0,), "save_models": True, "explain": True, "push_results": True},
    "run2": {"datasets": DATASETS, "save_models": True, "explain": True, "push_results": True},
}
DENSE_MODELS = "dense_models"  # folder next to the CSVs, read by src/explain.py
BATCH_SIZES: tuple[int, ...] = (1, 32, 256)
QUICK_BATCH_SIZES: tuple[int, ...] = (32,)
QUICK_SEEDS: tuple[int, ...] = (0,)
QUICK_FINETUNE_EPOCHS = 1
QUICK_SAMPLES_PER_SPLIT = 64
TRAIN_BATCH_SIZE: int = train_args([]).batch_size
PRECISION_DTYPES: dict[str, torch.dtype] = {"fp32": torch.float32, "fp16": torch.float16}

log = logging.getLogger("src.run")
SRC_LOG = logging.getLogger("src")  # parent of the run and explain loggers


@dataclass(frozen=True)
class Job:
    """One combination; it gives one result row per batch size."""

    dataset: str
    model: str
    seed: int
    method: str
    sparsity: float

    def __str__(self) -> str:
        return f"{self.dataset} {self.model} seed {self.seed} {self.method} {self.sparsity}"

    @property
    def random_seed(self) -> int:
        """Seed for pruning and fine-tuning, the same every time this combination runs."""
        return zlib.crc32(str(self).encode())


@dataclass(frozen=True)
class Settings:
    """What stays the same for every job of a run."""

    device: torch.device
    out_dir: Path
    quick: bool
    finetune_epochs: int
    batch_sizes: tuple[int, ...]
    git_commit: str
    save_models: bool = False


@dataclass(frozen=True)
class Loaded:
    """The unpruned model of one checkpoint and the data it was trained on."""

    model: nn.Module
    data: TimeSeriesDataset


@dataclass
class Summary:
    done: int = 0
    skipped: list[tuple[Job | str, str]] = field(default_factory=list)  # (job, reason)
    failed: list[Job | str] = field(default_factory=list)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--preset", choices=PRESETS, help="run1: pilot on FordA; run2: everything")
    p.add_argument("--datasets", nargs="+", choices=DATASETS)
    p.add_argument("--models", nargs="+", choices=MODEL_KINDS)
    p.add_argument("--methods", nargs="+", choices=METHODS)
    p.add_argument("--sparsities", nargs="+", type=float, choices=TARGET_SPARSITIES)
    p.add_argument("--seeds", nargs="+", type=int, help="default: every seed with a checkpoint")
    p.add_argument("--quick", action="store_true", help="tiny data, 1 epoch, CPU methods only")
    p.add_argument(
        "--save-models",
        action="store_true",
        default=None,
        help="save every pruned model as dense fp32 for src/explain.py (on in the presets)",
    )
    p.add_argument(
        "--explain",
        action="store_true",
        default=None,
        help="explain the saved models with src/explain.py at the end (on in the presets)",
    )
    p.add_argument(
        "--push-results",
        action="store_true",
        default=None,
        help="commit the CSVs and logs to results/<preset>-<date> and push (on in the presets)",
    )
    p.add_argument("--device", default="auto", help="auto, cpu, cuda")
    p.add_argument("--out", help="folder for CSVs, log and models (default: see above)")
    p.add_argument("--checkpoint-dir", default=str(CHECKPOINT_DIR))
    args = p.parse_args(argv)
    for key, value in (DEFAULTS | PRESETS.get(args.preset, {})).items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.quick and args.seeds is None:
        args.seeds = QUICK_SEEDS
    return args


def run(args: argparse.Namespace) -> Summary:
    """Run every job of `args`; log failures and go on. Returns what was done."""
    device = pick_device(args.device)
    quick_folder = args.quick or device.type == "cpu"  # append_row refuses CPU rows in raw/
    out_dir = Path(args.out or (QUICK_RESULTS_DIR if quick_folder else RAW_RESULTS_DIR))
    settings = Settings(
        device=device,
        out_dir=out_dir,
        quick=args.quick,
        finetune_epochs=QUICK_FINETUNE_EPOCHS if args.quick else FINETUNE_EPOCHS,
        batch_sizes=QUICK_BATCH_SIZES if args.quick else BATCH_SIZES,
        git_commit=git_commit(),
        save_models=args.save_models,
    )
    log_path = start_log(out_dir)
    try:
        log.info("settings: %s", vars(args))
        log.info("device %s, git commit %s, results in %s", device, settings.git_commit, out_dir)
        summary = Summary()
        plan = make_plan(args, settings, summary)
        run_plan(plan, settings, summary)
        if args.explain:
            explain_saved_models(args, settings, summary)
        log_summary(summary, log_path)
    finally:
        stop_log()
    if args.push_results:  # after stop_log, so the log file is complete
        push_results(out_dir, args.preset)
    return summary


def make_plan(
    args: argparse.Namespace, settings: Settings, summary: Summary
) -> dict[Path, list[Job]]:
    """{checkpoint: its jobs}, in the order they run."""
    methods = selected_methods(args.methods)
    plan = {}
    for dataset in args.datasets:
        for model in args.models:
            checkpoints = find_checkpoints(dataset, model, args, settings)
            if not checkpoints:
                summary.skipped.append((f"{dataset} {model}", "no checkpoint"))
            for seed, path in checkpoints.items():
                plan[path] = jobs_for(dataset, model, seed, methods, args.sparsities)
    return plan


def explain_saved_models(args: argparse.Namespace, settings: Settings, summary: Summary) -> None:
    """Run src/explain.py on the saved models of this run; rows go to <out>/explain/."""
    from src import explain  # imported here because src.explain imports this module

    out = settings.out_dir
    argv = ["--run-dir", str(out), "--out", str(out / "explain"), "--plot", *selection_argv(args)]
    methods = [m for m in args.methods if m != REFERENCE]
    if methods:
        argv += ["--methods", *methods]
    if settings.quick:
        argv.append("--quick")
    log.info("explaining the saved models")
    try:
        explain.explain_models(explain.parse_args(argv))
    except Exception as e:  # noqa: BLE001  the pruning results are kept either way
        log.error("FAILED explanations: %s: %s", type(e).__name__, e)
        log.debug("traceback for the explanations", exc_info=True)
        summary.failed.append("explanations")


def selection_argv(args: argparse.Namespace) -> list[str]:
    """The --datasets, --models, --sparsities and --seeds of `args` as command-line options."""
    argv = ["--datasets", *args.datasets, "--models", *args.models]
    argv += ["--sparsities", *map(str, args.sparsities)]
    if args.seeds:
        argv += ["--seeds", *map(str, args.seeds)]
    return argv


def selected_methods(names: list[str]) -> list[str]:
    """`names` plus the reference and the methods they derive from, in registry order."""
    wanted = {REFERENCE, *names}
    wanted |= {METHODS[n].derived_from for n in names if METHODS[n].derived_from}
    return [name for name in METHODS if name in wanted]


def jobs_for(
    dataset: str, model: str, seed: int, methods: list[str], sparsities: list[float]
) -> list[Job]:
    jobs = [Job(dataset, model, seed, REFERENCE, 0.0)]
    for sparsity in sparsities:
        jobs += [Job(dataset, model, seed, m, sparsity) for m in methods if m != REFERENCE]
    return jobs


def find_checkpoints(
    dataset: str, model: str, args: argparse.Namespace, settings: Settings
) -> dict[int, Path]:
    """{seed: checkpoint} for the requested seeds; quick mode trains one if there is none."""
    found = checkpoint_paths(dataset, model, args.checkpoint_dir)
    if not found and settings.quick:
        found = {0: quick_checkpoint(dataset, model, Path(args.checkpoint_dir), settings.device)}
    return {seed: path for seed, path in found.items() if args.seeds is None or seed in args.seeds}


def quick_checkpoint(dataset: str, model: str, folder: Path, device: torch.device) -> Path:
    """A model trained in quick mode, like the tests use; reused if it already exists."""
    path = folder / checkpoint_name(dataset, model, 0).replace(".pt", "_quick.pt")
    if not path.exists():
        log.info("no checkpoint for %s %s: training a quick model", dataset, model)
        dirs = ["--checkpoint-dir", str(folder), "--results-dir", str(folder)]
        options = ["--quick", "--dataset", dataset, "--model", model, "--device", device.type]
        train(train_args([*options, *dirs]))
    return path


def run_plan(plan: dict[Path, list[Job]], settings: Settings, summary: Summary) -> None:
    total = sum(len(jobs) for jobs in plan.values())
    datasets: dict[tuple[str, int], TimeSeriesDataset] = {}
    finished, seconds_running = 0, 0.0
    for path, jobs in plan.items():
        try:
            loaded = load(path, jobs[0].dataset, settings, datasets)
        except Exception as e:  # noqa: BLE001  the other checkpoints can still run
            log.error("FAILED to load %s: %s: %s", path, type(e).__name__, e)
            log.debug("traceback for %s", path, exc_info=True)
            summary.failed += jobs
            finished += len(jobs)
            continue
        for job in jobs:
            start = time.perf_counter()
            status = run_job_safely(job, loaded, settings, summary)
            if status in ("done", "FAILED"):
                seconds_running += time.perf_counter() - start
            finished += 1
            left = eta(seconds_running, summary, total - finished)
            log.info("[%d/%d] %s %s%s", finished, total, status, job, left)


def load(
    path: Path, dataset: str, settings: Settings, cache: dict[tuple[str, int], TimeSeriesDataset]
) -> Loaded:
    """Load a checkpoint and its data, padded to the model's patch length (data is cached)."""
    model, ckpt = load_checkpoint(path)
    key = (dataset, ckpt["config"]["patch_len"])
    if key not in cache:
        data = load_dataset(dataset, pad_to_multiple=key[1])
        if settings.quick:
            data = quick_subset(data, n_per_split=QUICK_SAMPLES_PER_SPLIT, seed=0)
        cache[key] = data
    return Loaded(model=model.to(settings.device).eval(), data=cache[key])


def eta(seconds_running: float, summary: Summary, remaining: int) -> str:
    """Remaining time, from the average time of the jobs that ran (not the skipped ones)."""
    ran = summary.done + len(summary.failed)
    if ran == 0 or remaining == 0:
        return ""
    seconds = round(seconds_running / ran * remaining)
    return f"  (about {timedelta(seconds=seconds)} left)"


def run_job_safely(job: Job, loaded: Loaded, settings: Settings, summary: Summary) -> str:
    """Run one job; an error is logged with its traceback and the run goes on."""
    try:
        reason = run_job(job, loaded, settings)
    except Exception as e:  # noqa: BLE001  any error in one job must not stop a long run
        log.error("FAILED %s: %s: %s", job, type(e).__name__, e)
        log.debug("traceback for %s", job, exc_info=True)
        summary.failed.append(job)
        return "FAILED"
    if reason:
        summary.skipped.append((job, reason))
        return f"skipped ({reason})"
    summary.done += 1
    return "done"


def run_job(job: Job, loaded: Loaded, settings: Settings) -> str | None:
    """Prune, evaluate, measure and write the rows of `job`. Returns a reason if skipped."""
    method = METHODS[job.method]
    if method.needs_gpu and (settings.quick or settings.device.type != "cuda"):
        return "needs a CUDA GPU, skipped on the CPU and in --quick mode"
    csv_path = settings.out_dir / results_path(job.dataset, job.model, job.method, quick=True).name
    if is_done(csv_path, job):
        return "already in the results"
    result = pruned_result(job, loaded, settings)
    if settings.save_models:
        save_dense_model(job, result, loaded, settings)
    for row in result_rows(job, result, loaded.data, settings):
        append_row(csv_path, row)
    return None


def is_done(csv_path: Path, job: Job) -> bool:
    """Whether the CSV of this dataset, model and method has a row for this sparsity and seed."""
    if not csv_path.exists():
        return False
    with csv_path.open(newline="") as f:
        return any(
            float(row["target_sparsity"]) == job.sparsity and int(row["seed"]) == job.seed
            for row in csv.DictReader(f)
        )


def pruned_result(job: Job, loaded: Loaded, settings: Settings) -> PrunedResult:
    """Prune for `job`; derived methods convert the saved model of the method they build on."""
    method = METHODS[job.method]
    if method.derived_from is not None:
        base = pruned_result(replace(job, method=method.derived_from), loaded, settings)
        return method.derive(base.model)
    if not is_base(job.method):
        return prune(job, loaded, settings)
    path = saved_model_path(settings.out_dir, job)
    if path.exists():
        return torch.load(path, map_location=settings.device, weights_only=False)
    result = prune(job, loaded, settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, path)
    return result


def is_base(name: str) -> bool:
    return any(method.derived_from == name for method in METHODS.values())


def saved_model_path(out_dir: Path, job: Job, folder: str = "models") -> Path:
    name = f"{job.dataset}_{job.model}_{job.method}_s{job.sparsity}_seed{job.seed}.pt"
    return out_dir / folder / name


def save_dense_model(job: Job, result: PrunedResult, loaded: Loaded, settings: Settings) -> Path:
    """Save a dense fp32 copy of the pruned model in dense_models/, with its counts.

    The whole module is saved, so shrunk layers and removed blocks come back as they are.
    A derived method (SNACK) saves the model it was converted from: same weights, same
    function, and layers that give input gradients.
    """
    model = result.model
    method = METHODS[job.method]
    if method.derived_from is not None:
        model = pruned_result(replace(job, method=method.derived_from), loaded, settings).model
    path = saved_model_path(settings.out_dir, job, DENSE_MODELS)
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = {
        "model": dense_copy(model),
        "actual_sparsity": result.actual_sparsity,
        "nonzero_params": result.nonzero_params,
    }
    torch.save(saved, path)
    return path


def dense_copy(model: nn.Module) -> nn.Module:
    """An fp32 copy on the CPU with plain nn.Linear layers, giving the same outputs.

    Masks are applied for good and 2:4 weights are stored dense again. SNACK layers are
    not converted: save the masked model SNACK was made from instead.
    """
    dense = masking.make_permanent(model)  # a copy, also for a model without masks
    for layer in dense.modules():
        if isinstance(layer, nn.Linear) and isinstance(layer.weight, SparseSemiStructuredTensor):
            layer.weight = nn.Parameter(layer.weight.to_dense())
    return dense.float().cpu().eval()


def prune(job: Job, loaded: Loaded, settings: Settings) -> PrunedResult:
    set_seed(job.random_seed)
    loaders = make_dataloaders(loaded.data, batch_size=TRAIN_BATCH_SIZE, seed=job.random_seed)
    return METHODS[job.method].prune(
        loaded.model, job.sparsity, loaders["train"], loaders["val"], settings.finetune_epochs
    )


def result_rows(
    job: Job, result: PrunedResult, data: TimeSeriesDataset, settings: Settings
) -> list[dict[str, object]]:
    """One row per batch size; test accuracy is measured once and repeated on every row."""
    dtype = PRECISION_DTYPES[result.precision]
    test_loader = make_dataloaders(data, batch_size=TRAIN_BATCH_SIZE)["test"]
    test_accuracy = evaluate(result.model, test_loader, settings.device, dtype)["acc"]
    common = {
        "dataset": job.dataset,
        "model": job.model,
        "method": job.method,
        "target_sparsity": job.sparsity,
        "actual_sparsity": result.actual_sparsity,
        "seed": job.seed,
        "precision": result.precision,
        "device": settings.device.type,
        "test_accuracy": test_accuracy,
        "nonzero_params": result.nonzero_params,
        "git_commit": settings.git_commit,
    }
    rows = []
    for batch_size in settings.batch_sizes:
        x = measure_batch(data, batch_size).to(settings.device, dtype)
        timestamp = datetime.now().isoformat(timespec="seconds")
        measured = measure(result.model, x, settings.device)
        rows.append(common | {"batch_size": batch_size, "timestamp": timestamp} | measured)
    return rows


def measure_batch(data: TimeSeriesDataset, batch_size: int) -> torch.Tensor:
    """`batch_size` test series, repeated when the test set is smaller."""
    index = np.arange(batch_size) % len(data.X_test)
    return torch.from_numpy(data.X_test[index])


def git_commit() -> str:
    command = ["git", "rev-parse", "--short", "HEAD"]
    return subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def start_log(out_dir: Path) -> Path:
    """Log to the console and to out_dir/run_<time>.log (the file also gets tracebacks).

    The handlers sit on the "src" logger, so the log of src/explain.py lands there too.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"run_{datetime.now():%Y-%m-%d_%H%M%S}.log"
    to_file = logging.FileHandler(path, encoding="utf-8")
    to_file.setLevel(logging.DEBUG)
    to_console = logging.StreamHandler()
    to_console.setLevel(logging.INFO)
    for handler in (to_file, to_console):
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
        SRC_LOG.addHandler(handler)
    SRC_LOG.setLevel(logging.DEBUG)
    return path


def stop_log() -> None:
    for handler in list(SRC_LOG.handlers):
        handler.close()
        SRC_LOG.removeHandler(handler)


def log_summary(summary: Summary, log_path: Path) -> None:
    log.info(
        "summary: %d done, %d skipped, %d failed",
        summary.done,
        len(summary.skipped),
        len(summary.failed),
    )
    reasons: dict[str, list[str]] = {}
    for job, reason in summary.skipped:
        reasons.setdefault(reason, []).append(str(job))
    for reason, jobs in reasons.items():
        log.info("  skipped, %s: %d (e.g. %s)", reason, len(jobs), jobs[0])
    for job in summary.failed:
        log.info("  failed: %s", job)
    if summary.failed:
        log.info("  tracebacks in %s", log_path)


def main(argv: list[str] | None = None) -> None:
    summary = run(parse_args(argv))
    raise SystemExit(1 if summary.failed else 0)


if __name__ == "__main__":
    main()

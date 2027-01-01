"""Integrated Gradients: do the pruned models still look at the same time steps?

    python -m src.explain --quick                    # CPU smoke test, a few minutes
    python -m src.explain --run-dir results/raw --plot
    python -m src.explain --methods masking --sparsities 0.9 --seeds 0 1

Every pruned model is compared with the unpruned model of the same dataset, model type
and seed, on the same stratified test series. The models are the dense fp32 copies that
`python -m src.run --save-models` writes to <run dir>/dense_models/ (the presets always
do), so this runs on any computer, without a GPU or the checkpoints. One row per model
goes to results/explain/ (results/explain/quick/ for --quick, or --out). Models already
in the CSV are skipped. Choices and reasons: docs/interface.md.
"""

from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from captum.attr import IntegratedGradients
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from scipy.stats import spearmanr

from src.data import DATASETS, TimeSeriesDataset, load_dataset, stratified_subset_indices
from src.interface import (
    CHECKPOINT_DIR,
    EXPLAIN_RESULTS_DIR,
    QUICK_RESULTS_DIR,
    RAW_RESULTS_DIR,
    TARGET_SPARSITIES,
    append_explain_row,
    explain_path,
)
from src.models import MODEL_KINDS
from src.run import (
    DENSE_MODELS,
    METHODS,
    REFERENCE,
    Job,
    git_commit,
    is_done,
    jobs_for,
    saved_model_path,
    selection_argv,
)
from src.run import parse_args as run_args
from src.run import run as run_experiments

N_SERIES = 200
N_STEPS = 50
QUICK_N_SERIES = 32
QUICK_N_STEPS = 8
SUBSET_SEED = 0  # the same test series for every model
RANDOM_ORDER_SEED = 0  # the same random deletion order for every model
BASELINE = 0.0  # the data is normalised, so 0 is the training mean
TOP_FRACTION = 0.1
DELETION_FRACTIONS: tuple[float, ...] = tuple(i * 0.05 for i in range(11))  # 0%, 5%, ..., 50%
INTERNAL_BATCH_SIZE = 512  # inputs per forward pass inside Integrated Gradients
QUICK_METHODS: tuple[str, ...] = ("masking", "layers")
PLOT_SERIES = 0  # which series of the subset the poster plot shows

log = logging.getLogger("src.explain")


@dataclass(frozen=True)
class Subset:
    """The test series that are explained, padded like the model input."""

    x: torch.Tensor  # (n, channels, padded length)
    y: torch.Tensor  # true labels, the class every model is explained for
    orig_length: int  # time steps before padding; later steps are dropped


@dataclass(frozen=True)
class SavedModel:
    model: nn.Module
    actual_sparsity: float


@dataclass(frozen=True)
class Settings:
    run_dir: Path
    out_dir: Path
    n_series: int
    n_steps: int
    git_commit: str


# --------------------------------------------------------------------------- attributions


def explain_subset(data: TimeSeriesDataset, n_series: int) -> Subset:
    """A fixed stratified subset of the test set; it depends only on the test labels."""
    index = stratified_subset_indices(data.y_test, n_series, data.n_classes, SUBSET_SEED)
    return Subset(
        x=torch.from_numpy(data.X_test[index]),
        y=torch.from_numpy(data.y_test[index]),
        orig_length=data.orig_length,
    )


def attributions(model: nn.Module, subset: Subset, n_steps: int) -> torch.Tensor:
    """Signed Integrated Gradients for the true class, (n, channels, orig_length).

    Computed on the padded input, then the padded time steps are dropped.
    """
    model.eval()
    attr = IntegratedGradients(model).attribute(
        subset.x,
        baselines=BASELINE,
        target=subset.y,
        n_steps=n_steps,
        internal_batch_size=INTERNAL_BATCH_SIZE,
    )
    return attr[..., : subset.orig_length].detach()


def importance(attr: torch.Tensor) -> torch.Tensor:
    """Importance per time step: the absolute attributions summed over channels, (n, steps)."""
    return attr.abs().sum(dim=1)


# --------------------------------------------------------------------------- metrics


def spearman_per_series(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """Spearman rank correlation of two importance maps, one value per series."""
    return np.array([spearmanr(x, y).statistic for x, y in zip(a.numpy(), b.numpy())])


def top_overlap_per_series(
    a: torch.Tensor, b: torch.Tensor, fraction: float = TOP_FRACTION
) -> np.ndarray:
    """Share of the top `fraction` time steps of `a` that are also in the top of `b`."""
    k = max(1, math.ceil(fraction * a.shape[1]))
    top_a = torch.zeros_like(a, dtype=torch.bool).scatter_(1, a.topk(k, dim=1).indices, True)
    top_b = torch.zeros_like(b, dtype=torch.bool).scatter_(1, b.topk(k, dim=1).indices, True)
    return ((top_a & top_b).sum(dim=1) / k).numpy()


@torch.no_grad()
def accuracy(model: nn.Module, subset: Subset) -> float:
    return float((model(subset.x).argmax(dim=1) == subset.y).float().mean())


@torch.no_grad()
def true_class_probability(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return model(x).softmax(dim=1).gather(1, y[:, None]).squeeze(1)


def deletion_curve(model: nn.Module, subset: Subset, order: torch.Tensor) -> torch.Tensor:
    """True-class probability with the first time steps of `order` set to the baseline.

    `order` is (n, orig_length), most important step first. One column per fraction in
    DELETION_FRACTIONS, so column 0 is the probability of the untouched series.
    """
    n_channels = subset.x.shape[1]
    curve = []
    for fraction in DELETION_FRACTIONS:
        k = round(fraction * subset.orig_length)
        steps = order[:, None, :k].expand(-1, n_channels, -1)
        x = subset.x.scatter(2, steps, BASELINE)
        curve.append(true_class_probability(model, x, subset.y))
    return torch.stack(curve, dim=1)


def deletion_auc(curve: torch.Tensor) -> float:
    """Area under the mean deletion curve over 0-50%, divided by 0.5: the mean probability."""
    mean_curve = curve.mean(dim=0).numpy()
    return float(np.trapezoid(mean_curve, DELETION_FRACTIONS) / DELETION_FRACTIONS[-1])


def random_order(n_series: int, n_steps: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(RANDOM_ORDER_SEED)
    return torch.rand(n_series, n_steps, generator=generator).argsort(dim=1)


def metrics(
    model: nn.Module, subset: Subset, reference_importance: torch.Tensor, n_steps: int
) -> dict[str, float]:
    """The metric columns of an explanation row for `model`."""
    imp = importance(attributions(model, subset, n_steps))
    spearman = spearman_per_series(imp, reference_importance)
    overlap = top_overlap_per_series(imp, reference_importance)
    most_important_first = imp.argsort(dim=1, descending=True)
    return {
        "spearman_mean": float(spearman.mean()),
        "spearman_std": float(spearman.std()),
        "top10_overlap_mean": float(overlap.mean()),
        "top10_overlap_std": float(overlap.std()),
        "deletion_auc": deletion_auc(deletion_curve(model, subset, most_important_first)),
        "deletion_auc_random": deletion_auc(
            deletion_curve(model, subset, random_order(*imp.shape))
        ),
        "subset_accuracy": accuracy(model, subset),
    }


# --------------------------------------------------------------------------- models and rows


def load_saved_model(path: Path) -> SavedModel:
    """A dense model saved by src.run --save-models.

    The file holds a whole pickled module (shrunk layers and removed blocks have no fixed
    config), so it needs weights_only=False, which can run code from the file. Only load
    models from a run folder that our own run script wrote.
    """
    saved = torch.load(path, map_location="cpu", weights_only=False)
    return SavedModel(model=saved["model"].eval(), actual_sparsity=saved["actual_sparsity"])


def explain_row(
    job: Job, saved: SavedModel, subset: Subset, reference_importance: torch.Tensor, s: Settings
) -> dict[str, object]:
    return {
        "dataset": job.dataset,
        "model": job.model,
        "method": job.method,
        "target_sparsity": job.sparsity,
        "actual_sparsity": saved.actual_sparsity,
        "seed": job.seed,
        "n_samples": len(subset.y),
        **metrics(saved.model, subset, reference_importance, s.n_steps),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": s.git_commit,
    }


def model_path(run_dir: Path, job: Job) -> Path:
    return saved_model_path(run_dir, job, DENSE_MODELS)


def saved_seeds(run_dir: Path, dataset: str, model: str) -> list[int]:
    """Seeds that have a saved unpruned model in `run_dir`."""
    before_seed = model_path(run_dir, Job(dataset, model, "", REFERENCE, 0.0)).stem
    paths = (run_dir / DENSE_MODELS).glob(f"{before_seed}*.pt")
    return sorted(int(s) for s in (p.stem.removeprefix(before_seed) for p in paths) if s.isdigit())


# --------------------------------------------------------------------------- running


def explain_checkpoint(jobs: list[Job], s: Settings, data_cache: dict) -> tuple[int, int]:
    """Explain the models of one dataset, model type and seed. Returns (done, skipped).

    `jobs[0]` is the unpruned model, which every other model is compared with.
    """
    if not model_path(s.run_dir, jobs[0]).exists():
        log.info("skipped %s and its pruned models: no saved model in %s", jobs[0], s.run_dir)
        return 0, len(jobs)
    todo = [
        j for j in jobs if not is_done(explain_path(j.dataset, j.model, j.method, s.out_dir), j)
    ]
    missing = [j for j in todo if not model_path(s.run_dir, j).exists()]
    for job in missing:
        log.info("skipped %s: no saved model in %s", job, s.run_dir / DENSE_MODELS)
    todo = [j for j in todo if j not in missing]
    skipped = len(jobs) - len(todo)
    if not todo:
        return 0, skipped
    reference = load_saved_model(model_path(s.run_dir, jobs[0]))
    subset = subset_for(jobs[0].dataset, reference.model, s.n_series, data_cache)
    reference_importance = importance(attributions(reference.model, subset, s.n_steps))
    for job in todo:
        saved = reference if job == jobs[0] else load_saved_model(model_path(s.run_dir, job))
        row = explain_row(job, saved, subset, reference_importance, s)
        append_explain_row(explain_path(job.dataset, job.model, job.method, s.out_dir), row)
        log.info(
            "done %s: spearman %.3f, top-10%% overlap %.3f, deletion auc %.3f (random %.3f)",
            job,
            row["spearman_mean"],
            row["top10_overlap_mean"],
            row["deletion_auc"],
            row["deletion_auc_random"],
        )
    return len(todo), skipped


def subset_for(dataset: str, model: nn.Module, n_series: int, cache: dict) -> Subset:
    """The explained series, padded to the model's patch length (the data is cached)."""
    patch_len = model.config.patch_len
    if (dataset, patch_len) not in cache:
        cache[dataset, patch_len] = load_dataset(dataset, pad_to_multiple=patch_len)
    return explain_subset(cache[dataset, patch_len], n_series)


def run(args: argparse.Namespace) -> tuple[int, int]:
    """Explain every selected model, after making the quick models for --quick."""
    if args.quick:
        make_quick_models(args)
    return explain_models(args)


def explain_models(args: argparse.Namespace) -> tuple[int, int]:
    """Explain every selected model saved in args.run_dir; returns (done, skipped)."""
    s = Settings(
        run_dir=Path(args.run_dir),
        out_dir=Path(args.out),
        n_series=QUICK_N_SERIES if args.quick else N_SERIES,
        n_steps=QUICK_N_STEPS if args.quick else N_STEPS,
        git_commit=git_commit(),
    )
    log.info(
        "%d series, %d steps, models from %s, rows to %s",
        s.n_series,
        s.n_steps,
        s.run_dir,
        s.out_dir,
    )
    done = skipped = 0
    data_cache: dict = {}
    for dataset in args.datasets:
        for model in args.models:
            seeds = args.seeds or saved_seeds(s.run_dir, dataset, model)
            if not seeds:
                log.info("skipped %s %s: no saved unpruned model in %s", dataset, model, s.run_dir)
            for seed in seeds:
                jobs = jobs_for(dataset, model, seed, args.methods, args.sparsities)
                d, k = explain_checkpoint(jobs, s, data_cache)
                done, skipped = done + d, skipped + k
                if args.plot:
                    plot_checkpoint(jobs, s, data_cache, max(args.sparsities))
    log.info("summary: %d done, %d skipped", done, skipped)
    return done, skipped


def make_quick_models(args: argparse.Namespace) -> None:
    """Run src.run --quick --save-models into the run folder; finished jobs are skipped."""
    argv = ["--quick", "--save-models", "--out", args.run_dir]
    argv += ["--checkpoint-dir", args.checkpoint_dir, "--methods", *args.methods]
    run_experiments(run_args([*argv, *selection_argv(args)]))


# --------------------------------------------------------------------------- plot

# Diverging blue <-> red with a neutral gray midpoint; red pushes towards the true class.
ATTRIBUTION_COLORS = LinearSegmentedColormap.from_list(
    "attribution", ["#257de0", "#efefef", "#ec4647"]
)
SERIES_COLOR = "#191919"
TEXT_SECONDARY = "#666666"


def plot_attributions(
    series: np.ndarray, panels: dict[str, np.ndarray], title: str, path: Path
) -> Path:
    """One test series with the signed attributions of each model behind it, as PNG.

    `series` is (channels, steps); `panels` maps a label to signed attributions of the same
    shape. The background colour is the attribution summed over channels, scaled per panel
    (red pushes towards the true class, blue away from it); the line is channel 0.
    """
    steps = np.arange(series.shape[1])
    fig = Figure(figsize=(8, 1.4 * len(panels) + 0.6), layout="constrained")
    axes = fig.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0]
    low, high = float(series[0].min()), float(series[0].max())
    margin = 0.05 * (high - low or 1.0)
    for ax, (label, attr) in zip(axes, panels.items()):
        signed = attr.sum(axis=0)
        scale = float(np.abs(signed).max()) or 1.0
        ax.imshow(
            signed[None, :],
            cmap=ATTRIBUTION_COLORS,
            vmin=-scale,
            vmax=scale,
            aspect="auto",
            extent=(-0.5, len(steps) - 0.5, low - margin, high + margin),
        )
        ax.plot(steps, series[0], color=SERIES_COLOR, linewidth=1.0)
        ax.set_ylabel(label, rotation=0, ha="right", va="center", color=SERIES_COLOR)
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(TEXT_SECONDARY)
        ax.tick_params(colors=TEXT_SECONDARY)
    key = "background: red pushes towards the true class, blue away (scaled per panel)"
    axes[-1].set_xlabel(f"time step\n{key}", color=TEXT_SECONDARY)
    fig.suptitle(title, color=SERIES_COLOR)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    return path


def plot_checkpoint(jobs: list[Job], s: Settings, data_cache: dict, sparsity: float) -> None:
    """The poster plot for one dataset, model type and seed: unpruned and each method."""
    shown = [j for j in jobs if j.method == REFERENCE or j.sparsity == sparsity]
    shown = [j for j in shown if model_path(s.run_dir, j).exists()]
    if not shown or shown[0].method != REFERENCE:
        return
    models = {job: load_saved_model(model_path(s.run_dir, job)).model for job in shown}
    first = shown[0]
    subset = subset_for(first.dataset, models[first], s.n_series, data_cache)
    pick = slice(PLOT_SERIES, PLOT_SERIES + 1)
    one = Subset(subset.x[pick], subset.y[pick], subset.orig_length)
    panels = {}
    for job, model in models.items():
        label = "unpruned" if job.method == REFERENCE else job.method
        panels[label] = attributions(model, one, s.n_steps)[0].numpy()
    series = one.x[0, :, : one.orig_length].numpy()
    title = f"{first.dataset} {first.model} seed {first.seed}, sparsity {sparsity}, "
    title += f"true class {int(one.y[0])}"
    name = f"attributions_{first.dataset}_{first.model}_seed{first.seed}.png"
    log.info("plot: %s", plot_attributions(series, panels, title, s.out_dir / name))


# --------------------------------------------------------------------------- CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    explained = [m for m in METHODS if m != REFERENCE]
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=["FordA"])
    p.add_argument("--models", nargs="+", choices=MODEL_KINDS, default=list(MODEL_KINDS))
    p.add_argument("--methods", nargs="+", choices=explained)
    p.add_argument("--sparsities", nargs="+", type=float, choices=TARGET_SPARSITIES)
    p.add_argument("--seeds", nargs="+", type=int, help="default: every seed with a saved model")
    p.add_argument(
        "--quick", action="store_true", help="few series and steps; runs src.run --quick first"
    )
    p.add_argument("--plot", action="store_true", help="poster plot at the highest sparsity")
    p.add_argument("--run-dir", help="the --out folder of src.run (default: results/raw)")
    p.add_argument("--out", help="folder for the CSVs and plots (default: see above)")
    p.add_argument("--checkpoint-dir", default=str(CHECKPOINT_DIR), help="for --quick")
    args = p.parse_args(argv)
    args.methods = args.methods or list(QUICK_METHODS if args.quick else explained)
    args.sparsities = args.sparsities or list(TARGET_SPARSITIES)
    args.run_dir = args.run_dir or str(QUICK_RESULTS_DIR if args.quick else RAW_RESULTS_DIR)
    args.out = args.out or str(EXPLAIN_RESULTS_DIR / "quick" if args.quick else EXPLAIN_RESULTS_DIR)
    return args


def main(argv: list[str] | None = None) -> None:
    to_console = logging.StreamHandler()
    to_console.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    log.addHandler(to_console)
    log.setLevel(logging.INFO)
    try:
        run(parse_args(argv))
    finally:
        log.removeHandler(to_console)


if __name__ == "__main__":
    main()

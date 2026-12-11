"""Data loading for the UCR/UEA time series classification datasets.

    python -m src.data                 # summary table for all four datasets
    python -m src.data FordA --pad 16  # one dataset, padded to a multiple of 16

All arrays have shape (n_samples, n_channels, length). The validation set is a
stratified part of the official training set; the official test set is untouched.
Normalisation statistics come from the training part only (after the validation split).
Parsed arrays are cached as data/<name>/<name>_arrays.npz, so later loads skip aeon.
"""

from __future__ import annotations

import argparse
import os
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from aeon.datasets import load_classification
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

DATASETS: tuple[str, ...] = ("FordA", "ElectricDevices", "StarLightCurves", "FaceDetection")
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
# Guards against division by zero for channels that are constant in the training part.
MIN_STD = 1e-8
CACHE_KEYS: tuple[str, ...] = ("X_train", "y_train", "X_test", "y_test", "class_names")


@dataclass
class TimeSeriesDataset:
    """A dataset split into train, validation and test, ready for training."""

    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    class_names: list[str]
    orig_length: int
    mean: np.ndarray | None = None
    std: np.ndarray | None = None

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def n_channels(self) -> int:
        return self.X_train.shape[1]

    @property
    def length(self) -> int:
        """Series length after padding; `orig_length` is the length before padding."""
        return self.X_train.shape[2]

    def splits(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """The three splits as {"train": (X, y), "val": (X, y), "test": (X, y)}."""
        return {
            "train": (self.X_train, self.y_train),
            "val": (self.X_val, self.y_val),
            "test": (self.X_test, self.y_test),
        }


def load_raw(name: str, data_dir: str | Path = DEFAULT_DATA_DIR) -> dict:
    """Load the official train and test split, from the .npz cache if it is usable."""
    path = cache_path(name, data_dir)
    raw = load_cache(path)
    if raw is None:
        raw = load_from_aeon(name, data_dir)
        save_cache(path, raw)
    return raw


def cache_path(name: str, data_dir: str | Path = DEFAULT_DATA_DIR) -> Path:
    """Location of the parsed arrays of a dataset: data/<name>/<name>_arrays.npz."""
    return Path(data_dir) / name / f"{name}_arrays.npz"


def load_cache(path: Path) -> dict | None:
    """Raw arrays from the cache, or None if the file is missing or broken."""
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as npz:
            raw = {key: npz[key] for key in CACHE_KEYS}
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None
    if not _is_valid_raw(raw):
        return None
    raw["class_names"] = raw["class_names"].tolist()
    return raw


def save_cache(path: Path, raw: dict) -> None:
    """Write the raw arrays to `path` via a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    arrays = {key: np.asarray(raw[key]) for key in CACHE_KEYS}
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    # An interrupted write leaves only the .tmp file, never a half-written cache.
    os.replace(tmp, path)


def _is_valid_raw(raw: dict) -> bool:
    """Basic consistency check of cached arrays."""
    return (
        all(
            raw[f"X_{split}"].ndim == 3
            and raw[f"X_{split}"].dtype == np.float32
            and raw[f"y_{split}"].ndim == 1
            and raw[f"y_{split}"].dtype.kind == "U"
            and len(raw[f"X_{split}"]) == len(raw[f"y_{split}"])
            for split in ("train", "test")
        )
        and raw["X_train"].shape[1:] == raw["X_test"].shape[1:]
    )


def load_from_aeon(name: str, data_dir: str | Path = DEFAULT_DATA_DIR) -> dict:
    """Parse the official split with aeon, downloading into `data_dir` if needed."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    raw = {}
    for split in ("train", "test"):
        X, y, meta = load_classification(
            name, split=split, extract_path=str(data_dir), return_metadata=True
        )
        if not isinstance(X, np.ndarray):
            raise ValueError(f"{name} has series of unequal length, which is not supported")
        raw[f"X_{split}"] = X.astype(np.float32)
        raw[f"y_{split}"] = np.asarray(y).astype(str)
        raw["class_names"] = [str(c) for c in meta["class_values"]]
    return raw


def encode_labels(y: np.ndarray, class_names: list[str]) -> np.ndarray:
    """Map labels to integers 0..n_classes-1 following the order of `class_names`."""
    index = {c: i for i, c in enumerate(class_names)}
    unknown = sorted(set(y.tolist()) - index.keys())
    if unknown:
        raise ValueError(f"labels {unknown} are not in class_names {class_names}")
    return np.array([index[label] for label in y.tolist()], dtype=np.int64)


def split_train_val(
    X: np.ndarray, y: np.ndarray, val_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified split of the official training set into train and validation parts."""
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}")
    if val_fraction == 0.0:
        return X, y, X[:0], y[:0]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_fraction, stratify=y, random_state=seed
    )
    return X_train, y_train, X_val, y_val


def channel_stats(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std over samples and time steps, shaped (n_channels,)."""
    mean = X.mean(axis=(0, 2), dtype=np.float64)
    std = X.std(axis=(0, 2), dtype=np.float64)
    return mean.astype(np.float32), np.maximum(std, MIN_STD).astype(np.float32)


def normalise(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply per-channel statistics, typically computed with `channel_stats` on train."""
    return ((X - mean[None, :, None]) / std[None, :, None]).astype(np.float32)


def pad_length(length: int, multiple: int) -> int:
    """Smallest multiple of `multiple` that is at least `length`."""
    if multiple < 1:
        raise ValueError(f"pad_to_multiple must be a positive integer, got {multiple}")
    return -(-length // multiple) * multiple


def pad_end(X: np.ndarray, length: int) -> np.ndarray:
    """Zero-pad the time axis at the end up to `length`."""
    extra = length - X.shape[2]
    if extra < 0:
        raise ValueError(f"cannot pad length {X.shape[2]} down to {length}")
    return np.pad(X, ((0, 0), (0, 0), (0, extra)))


def build_dataset(
    name: str,
    raw: dict,
    val_fraction: float = 0.2,
    split_seed: int = 0,
    normalise_data: bool = True,
    pad_to_multiple: int | None = None,
) -> TimeSeriesDataset:
    """Turn raw official splits (as returned by `load_raw`) into a TimeSeriesDataset."""
    class_names = raw["class_names"]
    y_train_full = encode_labels(raw["y_train"], class_names)
    y_test = encode_labels(raw["y_test"], class_names)
    X_train, y_train, X_val, y_val = split_train_val(
        raw["X_train"], y_train_full, val_fraction, split_seed
    )
    X_test = raw["X_test"]

    mean = std = None
    if normalise_data:
        mean, std = channel_stats(X_train)
        X_train, X_val, X_test = (normalise(X, mean, std) for X in (X_train, X_val, X_test))

    orig_length = X_train.shape[2]
    if pad_to_multiple is not None:
        # Padding after normalisation, so the padded zeros equal the training mean.
        length = pad_length(orig_length, pad_to_multiple)
        X_train, X_val, X_test = (pad_end(X, length) for X in (X_train, X_val, X_test))

    return TimeSeriesDataset(
        name=name,
        X_train=np.ascontiguousarray(X_train, dtype=np.float32),
        y_train=y_train,
        X_val=np.ascontiguousarray(X_val, dtype=np.float32),
        y_val=y_val,
        X_test=np.ascontiguousarray(X_test, dtype=np.float32),
        y_test=y_test,
        class_names=class_names,
        orig_length=orig_length,
        mean=mean,
        std=std,
    )


def load_dataset(
    name: str,
    val_fraction: float = 0.2,
    split_seed: int = 0,
    normalise: bool = True,
    pad_to_multiple: int | None = None,
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> TimeSeriesDataset:
    """Load a UCR/UEA dataset with a reproducible stratified validation split.

    `split_seed` only controls the train/validation split, so it is independent of
    the seed used to initialise or train a model.
    """
    raw = load_raw(name, data_dir)
    return build_dataset(name, raw, val_fraction, split_seed, normalise, pad_to_multiple)


def stratified_counts(class_counts: np.ndarray, n: int) -> np.ndarray:
    """How many samples to take per class so that the total is min(n, available).

    Proportional to the class sizes, with at least one sample per non-empty class
    when n allows it, and never more than a class has.
    """
    class_counts = np.asarray(class_counts, dtype=np.int64)
    total = int(class_counts.sum())
    if n >= total:
        return class_counts.copy()
    if n <= 0:
        return np.zeros_like(class_counts)

    target = n * class_counts / total
    take = np.minimum(np.floor(target).astype(np.int64), class_counts)
    present = class_counts > 0
    if n >= present.sum():
        take[present] = np.maximum(take[present], 1)
    while take.sum() > n:
        take[np.argmax(take)] -= 1
    while take.sum() < n:
        deficit = np.where(take < class_counts, target - take, -np.inf)
        take[np.argmax(deficit)] += 1
    return take


def stratified_subset_indices(y: np.ndarray, n: int, n_classes: int, seed: int) -> np.ndarray:
    """Sorted indices of a stratified random subset of at most `n` samples."""
    rng = np.random.default_rng(seed)
    take = stratified_counts(np.bincount(y, minlength=n_classes), n)
    chosen = [
        rng.choice(np.flatnonzero(y == c), size=k, replace=False)
        for c, k in enumerate(take)
        if k > 0
    ]
    if not chosen:
        return np.zeros(0, dtype=np.int64)
    return np.sort(np.concatenate(chosen))


def quick_subset(ds: TimeSeriesDataset, n_per_split: int = 64, seed: int = 0) -> TimeSeriesDataset:
    """Small stratified subset of every split, for fast runs on a CPU.

    A split with fewer than `n_per_split` samples is kept whole. Normalisation
    statistics are not recomputed, so the subset uses the full training statistics.
    """
    if n_per_split < 0:
        raise ValueError(f"n_per_split must be non-negative, got {n_per_split}")
    subsets = {}
    for split, (X, y) in ds.splits().items():
        idx = stratified_subset_indices(y, n_per_split, ds.n_classes, seed)
        subsets[f"X_{split}"], subsets[f"y_{split}"] = X[idx], y[idx]
    return replace(ds, **subsets)


def make_dataloaders(
    ds: TimeSeriesDataset, batch_size: int = 64, seed: int | None = None, num_workers: int = 0
) -> dict[str, DataLoader]:
    """PyTorch DataLoaders for train, val and test; only train is shuffled.

    Pass `seed` to make the training shuffle order reproducible.
    """
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    loaders = {}
    for split, (X, y) in ds.splits().items():
        tensors = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).long())
        is_train = split == "train"
        loaders[split] = DataLoader(
            tensors,
            batch_size=batch_size,
            shuffle=is_train,
            generator=generator if is_train else None,
            num_workers=num_workers,
        )
    return loaders


def format_summary(ds: TimeSeriesDataset) -> str:
    """Table with shapes, class balance and normalised train statistics of a dataset."""
    lines = [
        f"{ds.name}: {ds.n_classes} classes, {ds.n_channels} channel(s), "
        f"length {ds.length} (original {ds.orig_length})",
        f"  {'split':<6}{'shape':<22}class counts",
    ]
    for split, (X, y) in ds.splits().items():
        counts = np.bincount(y, minlength=ds.n_classes).tolist()
        lines.append(f"  {split:<6}{str(X.shape):<22}{counts}")
    mean = ds.X_train.mean(axis=(0, 2), dtype=np.float64)
    std = ds.X_train.std(axis=(0, 2), dtype=np.float64)
    lines.append(
        f"  train after normalisation, per channel: mean in [{mean.min():.3f}, {mean.max():.3f}], "
        f"std in [{std.min():.3f}, {std.max():.3f}]"
    )
    lines.append(f"  class names: {ds.class_names}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print a summary of the datasets.")
    parser.add_argument("names", nargs="*", default=list(DATASETS), help="dataset names")
    parser.add_argument("--pad", type=int, default=None, help="pad length to a multiple of this")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    args = parser.parse_args()
    for name in args.names:
        ds = load_dataset(name, pad_to_multiple=args.pad, data_dir=args.data_dir)
        print(format_summary(ds), end="\n\n")


if __name__ == "__main__":
    main()

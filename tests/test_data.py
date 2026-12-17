"""Tests for src/data.py.

pytest -m "not slow"   # fast unit tests on synthetic arrays
pytest -m slow         # loads the four real datasets (downloads them on first run)
"""

import numpy as np
import pytest
import torch

import src.data
from src.data import (
    DATASETS,
    build_dataset,
    cache_path,
    encode_labels,
    load_dataset,
    load_raw,
    make_dataloaders,
    quick_subset,
    stratified_counts,
)

CLASS_NAMES = ["b", "a", "c"]


def make_raw(
    class_sizes: tuple[int, ...] = (60, 30, 10),
    n_test: int = 40,
    n_channels: int = 2,
    length: int = 50,
    seed: int = 0,
) -> dict:
    """Synthetic raw data with string labels and a different offset and scale per channel."""
    rng = np.random.default_rng(seed)
    names = CLASS_NAMES[: len(class_sizes)]
    y_train = np.repeat(names, class_sizes)
    rng.shuffle(y_train)
    y_test = rng.choice(names, size=n_test)
    offset = np.arange(n_channels, dtype=np.float32)[None, :, None] * 5.0
    scale = np.arange(1, n_channels + 1, dtype=np.float32)[None, :, None]

    def series(n: int) -> np.ndarray:
        x = rng.normal(size=(n, n_channels, length)).astype(np.float32)
        return x * scale + offset

    return {
        "X_train": series(len(y_train)),
        "y_train": y_train,
        "X_test": series(n_test),
        "y_test": y_test,
        "class_names": names,
    }


def class_fractions(y: np.ndarray, n_classes: int) -> np.ndarray:
    return np.bincount(y, minlength=n_classes) / len(y)


def test_split_is_stratified() -> None:
    ds = build_dataset("syn", make_raw(), val_fraction=0.2, split_seed=0)
    assert len(ds.y_train) == 80 and len(ds.y_val) == 20
    np.testing.assert_allclose(class_fractions(ds.y_val, 3), [0.6, 0.3, 0.1])
    np.testing.assert_allclose(class_fractions(ds.y_train, 3), [0.6, 0.3, 0.1])


def test_split_is_reproducible_and_ignores_global_seeds() -> None:
    raw = make_raw()
    np.random.seed(1)
    torch.manual_seed(1)
    first = build_dataset("syn", raw, split_seed=3)
    np.random.seed(2)
    torch.manual_seed(2)
    second = build_dataset("syn", raw, split_seed=3)
    other = build_dataset("syn", raw, split_seed=4)
    np.testing.assert_array_equal(first.X_val, second.X_val)
    np.testing.assert_array_equal(first.y_val, second.y_val)
    assert not np.array_equal(first.X_val, other.X_val)


def test_split_does_not_change_test_set() -> None:
    raw = make_raw()
    ds = build_dataset("syn", raw, normalise_data=False)
    np.testing.assert_array_equal(ds.X_test, raw["X_test"])


def test_zero_val_fraction_gives_empty_val_split() -> None:
    ds = build_dataset("syn", make_raw(), val_fraction=0.0)
    assert ds.X_val.shape == (0, 2, 50) and ds.y_val.shape == (0,)
    assert len(ds.y_train) == 100


def test_normalisation_uses_train_part_only() -> None:
    raw = make_raw()
    plain = build_dataset("syn", raw, normalise_data=False, split_seed=0)
    ds = build_dataset("syn", raw, split_seed=0)

    expected_mean = plain.X_train.mean(axis=(0, 2))
    expected_std = plain.X_train.std(axis=(0, 2))
    np.testing.assert_allclose(ds.mean, expected_mean, atol=1e-5)
    np.testing.assert_allclose(ds.std, expected_std, atol=1e-5)

    # Statistics of the full official training set differ, so this also checks
    # that the validation samples were left out.
    full_mean = raw["X_train"].mean(axis=(0, 2))
    assert not np.allclose(ds.mean, full_mean, rtol=0, atol=1e-6)

    np.testing.assert_allclose(ds.X_train.mean(axis=(0, 2)), 0.0, atol=1e-5)
    np.testing.assert_allclose(ds.X_train.std(axis=(0, 2)), 1.0, atol=1e-4)
    for X_raw, X in ((plain.X_val, ds.X_val), (plain.X_test, ds.X_test)):
        expected = (X_raw - expected_mean[None, :, None]) / expected_std[None, :, None]
        np.testing.assert_allclose(X, expected, rtol=1e-4, atol=1e-5)


def test_normalisation_ignores_extreme_val_and_test_values() -> None:
    raw = make_raw()
    reference = build_dataset("syn", raw, split_seed=0)
    raw["X_test"] = raw["X_test"] * 1000 + 1e6
    changed = build_dataset("syn", raw, split_seed=0)
    np.testing.assert_array_equal(reference.mean, changed.mean)
    np.testing.assert_array_equal(reference.std, changed.std)


def test_constant_channel_does_not_divide_by_zero() -> None:
    raw = make_raw()
    raw["X_train"][:, 0, :] = 3.0
    ds = build_dataset("syn", raw)
    assert np.isfinite(ds.X_train).all() and np.isfinite(ds.X_test).all()


def test_labels_are_0_to_c_minus_1_with_one_mapping() -> None:
    raw = make_raw()
    ds = build_dataset("syn", raw, val_fraction=0.0)
    assert ds.class_names == ["b", "a", "c"]
    assert ds.n_classes == 3
    for y in (ds.y_train, ds.y_val, ds.y_test):
        assert y.dtype == np.int64
        assert set(y.tolist()) <= {0, 1, 2}
    assert set(ds.y_train.tolist()) == {0, 1, 2}
    np.testing.assert_array_equal(ds.y_test, encode_labels(raw["y_test"], CLASS_NAMES))
    np.testing.assert_array_equal(np.array(CLASS_NAMES)[ds.y_train], raw["y_train"])


def test_unknown_label_raises() -> None:
    with pytest.raises(ValueError, match="not in class_names"):
        encode_labels(np.array(["a", "z"]), CLASS_NAMES)


@pytest.mark.parametrize(
    ("length", "multiple", "expected"), [(50, 16, 64), (64, 16, 64), (1, 8, 8)]
)
def test_padding_length(length: int, multiple: int, expected: int) -> None:
    ds = build_dataset("syn", make_raw(length=length), pad_to_multiple=multiple)
    assert ds.length == expected and ds.orig_length == length
    for X in (ds.X_train, ds.X_val, ds.X_test):
        assert X.shape[2] == expected
        assert not X[:, :, length:].any()


def test_padding_keeps_data_and_statistics() -> None:
    raw = make_raw()
    plain = build_dataset("syn", raw)
    padded = build_dataset("syn", raw, pad_to_multiple=16)
    np.testing.assert_array_equal(padded.X_train[:, :, :50], plain.X_train)
    np.testing.assert_array_equal(padded.mean, plain.mean)


def test_invalid_padding_raises() -> None:
    with pytest.raises(ValueError):
        build_dataset("syn", make_raw(), pad_to_multiple=0)


def test_dtypes_and_shapes() -> None:
    ds = build_dataset("syn", make_raw())
    assert ds.n_channels == 2 and ds.length == 50
    for X, y in ds.splits().values():
        assert X.dtype == np.float32 and X.ndim == 3 and len(X) == len(y)


def test_quick_subset_sizes() -> None:
    ds = build_dataset("syn", make_raw(class_sizes=(300, 150, 50), n_test=200))
    small = quick_subset(ds, n_per_split=64)
    for X, y in small.splits().values():
        assert X.shape == (64, 2, 50) and y.shape == (64,)
    np.testing.assert_allclose(class_fractions(small.y_train, 3), [0.6, 0.3, 0.1], atol=0.02)
    assert small.class_names == ds.class_names and small.orig_length == ds.orig_length


def test_quick_subset_samples_come_from_the_split() -> None:
    ds = build_dataset("syn", make_raw(class_sizes=(300, 150, 50)))
    small = quick_subset(ds, n_per_split=20, seed=1)
    rows = {X.tobytes(): y for X, y in zip(ds.X_train, ds.y_train, strict=True)}
    for X, y in zip(small.X_train, small.y_train, strict=True):
        assert rows[X.tobytes()] == y


def test_quick_subset_is_reproducible() -> None:
    ds = build_dataset("syn", make_raw(class_sizes=(300, 150, 50)))
    np.testing.assert_array_equal(
        quick_subset(ds, seed=5).X_train, quick_subset(ds, seed=5).X_train
    )
    assert not np.array_equal(quick_subset(ds, seed=5).X_train, quick_subset(ds, seed=6).X_train)


def test_quick_subset_larger_than_split_keeps_whole_split() -> None:
    ds = build_dataset("syn", make_raw(class_sizes=(30, 15, 5), n_test=10))
    small = quick_subset(ds, n_per_split=64)
    for (_, y), (_, y_full) in zip(small.splits().values(), ds.splits().values(), strict=True):
        assert len(y) == len(y_full)
        np.testing.assert_array_equal(np.sort(y), np.sort(y_full))


def test_quick_subset_small_class_is_taken_whole() -> None:
    # 2 samples of class "c" while a proportional share of 64 would want more than 2.
    ds = build_dataset("syn", make_raw(class_sizes=(48, 30, 2)), val_fraction=0.0)
    small = quick_subset(ds, n_per_split=64)
    counts = np.bincount(small.y_train, minlength=3)
    assert counts.sum() == 64 and counts[2] == 2


def test_quick_subset_keeps_every_class_when_possible() -> None:
    ds = build_dataset("syn", make_raw(class_sizes=(500, 498, 2)), val_fraction=0.0)
    small = quick_subset(ds, n_per_split=10)
    assert (np.bincount(small.y_train, minlength=3) >= 1).all()


def test_quick_subset_with_empty_val_split() -> None:
    ds = build_dataset("syn", make_raw(), val_fraction=0.0)
    small = quick_subset(ds, n_per_split=16)
    assert small.X_val.shape == (0, 2, 50) and small.y_val.shape == (0,)
    assert len(small.y_train) == 16


def test_quick_subset_zero_and_negative() -> None:
    ds = build_dataset("syn", make_raw())
    assert all(len(y) == 0 for _, y in quick_subset(ds, n_per_split=0).splits().values())
    with pytest.raises(ValueError):
        quick_subset(ds, n_per_split=-1)


@pytest.mark.parametrize(
    ("counts", "n", "expected"),
    [
        ([60, 30, 10], 10, [6, 3, 1]),
        ([60, 30, 10], 200, [60, 30, 10]),
        ([98, 1, 1], 5, [3, 1, 1]),
        ([0, 50, 50], 10, [0, 5, 5]),
        ([5, 5, 5, 5], 2, None),
    ],
)
def test_stratified_counts(counts: list[int], n: int, expected: list[int] | None) -> None:
    take = stratified_counts(np.array(counts), n)
    assert take.sum() == min(n, sum(counts))
    assert (take <= np.array(counts)).all() and (take >= 0).all()
    if expected is not None:
        np.testing.assert_array_equal(take, expected)


def test_dataloaders() -> None:
    ds = build_dataset("syn", make_raw())
    loaders = make_dataloaders(ds, batch_size=16, seed=0)
    X, y = next(iter(loaders["train"]))
    assert X.dtype == torch.float32 and y.dtype == torch.int64
    assert X.shape == (16, 2, 50)
    assert sum(len(b[1]) for b in loaders["test"]) == len(ds.y_test)

    order = torch.cat([b[1] for b in loaders["test"]]).numpy()
    np.testing.assert_array_equal(order, ds.y_test)
    first = torch.cat([b[0] for b in make_dataloaders(ds, 16, seed=0)["train"]])
    again = torch.cat([b[0] for b in make_dataloaders(ds, 16, seed=0)["train"]])
    assert torch.equal(first, again)
    assert not torch.equal(first, torch.from_numpy(ds.X_train))


def test_dataloaders_with_empty_val_split() -> None:
    ds = build_dataset("syn", make_raw(), val_fraction=0.0)
    assert len(list(make_dataloaders(ds, batch_size=8)["val"])) == 0


class FakeAeon:
    """Stands in for aeon's load_classification and counts how often it is called."""

    def __init__(self) -> None:
        self.raw = make_raw()
        self.calls = 0

    def __call__(self, name: str, split: str, extract_path: str, return_metadata: bool):
        self.calls += 1
        meta = {"class_values": self.raw["class_names"]}
        return self.raw[f"X_{split}"].astype(np.float64), self.raw[f"y_{split}"], meta


@pytest.fixture
def fake_aeon(monkeypatch: pytest.MonkeyPatch) -> FakeAeon:
    fake = FakeAeon()
    monkeypatch.setattr(src.data, "load_classification", fake)
    return fake


def assert_same_raw(a: dict, b: dict) -> None:
    for key in ("X_train", "y_train", "X_test", "y_test"):
        np.testing.assert_array_equal(a[key], b[key])
        assert a[key].dtype == b[key].dtype
    assert a["class_names"] == b["class_names"]


def test_cache_is_written_and_reused(fake_aeon: FakeAeon, tmp_path) -> None:
    first = load_raw("Syn", tmp_path)
    assert fake_aeon.calls == 2
    assert cache_path("Syn", tmp_path).is_file()

    second = load_raw("Syn", tmp_path)
    assert fake_aeon.calls == 2
    assert_same_raw(first, second)
    assert second["X_train"].dtype == np.float32
    assert second["class_names"] == ["b", "a", "c"]


def test_cache_is_independent_of_settings(fake_aeon: FakeAeon, tmp_path) -> None:
    a = load_dataset("Syn", val_fraction=0.2, split_seed=0, data_dir=tmp_path)
    b = load_dataset("Syn", val_fraction=0.3, split_seed=1, pad_to_multiple=16, data_dir=tmp_path)
    assert fake_aeon.calls == 2
    assert len(a.y_val) == 20 and len(b.y_val) == 30 and b.length == 64
    np.testing.assert_array_equal(a.y_test, b.y_test)


@pytest.mark.parametrize("content", [b"", b"not a zip file", None])
def test_broken_cache_falls_back_to_aeon(fake_aeon: FakeAeon, tmp_path, content) -> None:
    path = cache_path("Syn", tmp_path)
    path.parent.mkdir(parents=True)
    if content is None:
        # A valid .npz that lacks the test arrays.
        np.savez(path, X_train=np.zeros((2, 1, 3), dtype=np.float32))
    else:
        path.write_bytes(content)

    raw = load_raw("Syn", tmp_path)
    assert fake_aeon.calls == 2
    assert_same_raw(raw, load_raw("Syn", tmp_path))
    assert fake_aeon.calls == 2


@pytest.mark.slow
@pytest.mark.parametrize("name", DATASETS)
def test_real_dataset(name: str) -> None:
    ds = load_dataset(name, pad_to_multiple=16)
    assert ds.length % 16 == 0 and ds.orig_length <= ds.length
    for X, y in ds.splits().values():
        assert X.dtype == np.float32 and y.dtype == np.int64
        assert X.shape[1:] == (ds.n_channels, ds.length)
        assert len(X) == len(y) > 0
        assert not np.isnan(X).any()
        assert y.min() >= 0 and y.max() < ds.n_classes
    assert set(ds.y_train.tolist()) == set(range(ds.n_classes))
    np.testing.assert_allclose(ds.X_train[:, :, : ds.orig_length].mean(axis=(0, 2)), 0, atol=1e-3)

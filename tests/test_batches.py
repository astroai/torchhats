"""Batches for several processes, workers and devices."""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
import torch
from torch.utils.data import DataLoader

import torchhats
from torchhats import _catalog


def ids(batches):
    return [batch["id"].tolist() for batch in batches]


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("count", [2, 7])
def test_even_shares(catalog, table, shuffle, count):
    """Each process gets the same number of rows, and no row comes twice."""
    where = pc.field("parallax") > 0
    for some, wanted in ((catalog, table), (catalog.cone(0, -10, 1).where(where), None)):
        if wanted is None:
            wanted = table.filter(pa.array(np.isin(table["id"], some.table(["id"])["id"])))
        made = [some.batches(50, ["id"], shuffle=shuffle, share=(rank, count), even=True) for rank in range(count)]
        for _ in range(2):
            found = [ids(batches) for batches in made]
            assert len({tuple(len(batch) for batch in batches) for batches in found}) == 1
            every = [i for batches in found for batch in batches for i in batch]
            assert len(set(every)) == len(every) == wanted.num_rows // count * count
            assert set(every) <= set(wanted["id"].to_pylist())
        if shuffle:
            assert every != sorted(every)


def test_the_same_number_of_steps(files, table):
    catalog = torchhats.open(files)
    for steps, share in ((3, (0, 1)), (250, (0, 1)), (100, (1, 3))):
        found = ids(catalog.batches(64, ["id"], shuffle=True, share=share, steps=steps))
        assert len(found) == steps
        counts = np.bincount([i for batch in found for i in batch])
        if steps == 250:
            # It starts again only after all rows.
            assert set(counts.tolist()) == {2, 3}
    with pytest.raises(ValueError, match="no rows for this process"):
        list(catalog[:2].batches(10, ["id"], share=(3, 4), steps=5))


@pytest.mark.parametrize("how", [{}, {"even": True}, {"steps": 21}])
def test_workers(files, table, how):
    catalog = torchhats.open(files)
    names = ["id", "name", "lightcurve", "parallax"]
    found = []
    for rank in range(2):
        batches = catalog.batches(100, names, shuffle=True, share=(rank, 2), **how)
        loader = DataLoader(batches, batch_size=None, num_workers=3, multiprocessing_context="spawn")
        some = list(loader)
        if "steps" in how:
            assert len(some) == 21
        found += some
    counts = np.bincount([i for some in ids(found) for i in some], minlength=table.num_rows)
    assert (counts == 1).all() or how and counts.max() == 1 or "steps" in how
    stars = table.sort_by("id")
    for batch in found[::10]:
        rows = stars.take(batch["id"].tolist())
        assert batch["name"] == rows["name"].to_pylist()
        assert torch.equal(batch.valid("parallax"), torch.tensor(rows["parallax"].is_valid().to_pylist()))
        assert batch["lightcurve"][1]["mag"].tolist() == rows["lightcurve"][1].as_py()["mag"]
        # Not the memory of all rows that were shuffled together.
        assert batch["id"].untyped_storage().nbytes() == batch["id"].nbytes


def test_libraries_and_devices(files, table):
    numbers = torchhats.open(files, library="numpy").cone(0, -10, 0.1).batches(100, ["id", "mag", "name", "parallax"])
    for batch in numbers:
        assert type(batch["id"]) is np.ndarray and type(batch["mag"].values) is np.ndarray
        assert type(batch.valid("parallax")) is np.ndarray and type(batch["name"]) is list
    away = torchhats.open(files, device="meta").batches(100, ["id", "mag"])
    assert next(iter(away))["id"].is_meta and next(iter(away))["mag"].values.is_meta
    with pytest.raises(ValueError, match="torch, jax or numpy"):
        torchhats.open(files, library="cupy")
    with pytest.raises(ValueError, match="no devices"):
        torchhats.open(files, library="numpy", device="cpu")


def test_jax(files, table):
    jax = pytest.importorskip("jax")
    catalog = torchhats.open(files, library="jax", device=jax.devices("cpu")[0])
    with pytest.raises(TypeError, match="jax_enable_x64"):
        catalog.read(["id"])
    with jax.enable_x64(True):
        batch = catalog.read(["id", "parallax", "lightcurve"])
    assert isinstance(batch["id"], jax.Array) and isinstance(batch["lightcurve"].values["mag"], jax.Array)
    assert sorted(batch["id"].tolist()) == list(range(table.num_rows))
    # Sums of light curves have gradients there too.
    curves = batch["lightcurve"]
    rows = np.repeat(np.arange(len(curves)), np.asarray(curves.lengths))
    slope = jax.grad(lambda mag: jax.ops.segment_sum(mag**2, rows, len(curves)).sum())(curves.values["mag"])
    assert np.allclose(slope, 2 * np.asarray(curves.values["mag"]))


def test_only_some_rows_are_in_memory(files, monkeypatch):
    """Groups wait to be read while there is no memory for them, but one is always at work."""
    waiting = []
    known = _catalog._ahead

    def ahead(jobs, pool, most, memory=0):
        def counted():
            for job in jobs:
                waiting.append(1)
                yield job

        for made in known(counted(), pool, most, memory):
            yield made, len(waiting)
            waiting.clear()

    with _catalog.ThreadPoolExecutor(4) as pool:
        jobs = [(lambda i=i: i, 10) for i in range(20)]
        found = list(ahead(jobs, pool, 4, 25))
        assert [i for i, _ in found] == list(range(20)) and max(count for _, count in found) <= 3
        jobs = [(lambda i=i: i, 100) for i in range(20)]
        assert [i for i, _ in ahead(jobs, pool, 4, 25)] == list(range(20))


def test_wrong_batches(files):
    catalog = torchhats.open(files)
    for how in ({"size": 0}, {"size": 1, "mix": 0}, {"size": 1, "steps": 0}, {"size": 1, "share": (2, 2)}):
        with pytest.raises(ValueError):
            catalog.batches(**how)
    with pytest.raises(KeyError, match="no column nothing"):
        list(catalog.batches(10, ["nothing"]))


def test_gradients_flow_from_a_catalog(files):
    """The usual use: light curves through a model, on any device."""
    batch = next(iter(torchhats.open(files).cone(0, -10, 1).batches(64, ["mag", "parallax"])))
    weight = torch.ones((), requires_grad=True)
    mean = torchhats.Ragged(batch["mag"].values * weight, batch["mag"].offsets).reduce("mean")
    mean.nansum().backward()
    assert weight.grad.item() == pytest.approx(mean.nansum().item(), rel=1e-5)

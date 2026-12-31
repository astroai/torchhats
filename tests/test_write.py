"""Catalogs that were written, read again by torchhats, and by hats and LSDB if they are there."""

import warnings

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import torch

import torchhats
from torchhats import Batch, Ragged, _sky, _write


@pytest.fixture(params=["in memory", "in files"])
def memory(request, monkeypatch):
    """Rows that wait in files are written as those in memory."""
    if request.param == "in files":
        monkeypatch.setattr(_write, "_MEMORY", 200_000)
        monkeypatch.setattr(_write, "_GROUP", 512)


def in_pieces(table):
    return (table.slice(start, 700) for start in range(0, table.num_rows, 700))


def test_all_rows_are_there_again(table, tmp_path, memory):
    rows = table.drop(["_healpix_29"]).take(np.random.default_rng(0).permutation(table.num_rows))
    catalog = torchhats.write(tmp_path / "stars", in_pieces(rows), size=400, properties={"obs_title": "Some stars"})
    assert catalog.table().sort_by("id").equals(table.sort_by("id").combine_chunks())
    assert catalog.count() == int(catalog.properties["hats_nrows"]) == table.num_rows
    assert catalog.properties["obs_title"] == "Some stars" and catalog.properties["obs_collection"] == "stars"
    finest = table["_healpix_29"].to_numpy()
    sizes = []
    for part in catalog.parts:
        found = pq.read_table(part.place)
        pixels = found["_healpix_29"].to_numpy()
        assert (np.diff(pixels) >= 0).all() and (pixels >> 2 * (29 - part.order) == part.pixel).all()
        sizes.append(found.num_rows)
        # A larger pixel would have too many rows.
        if part.order:
            assert (finest >> 2 * (30 - part.order) == part.pixel >> 2).sum() > 400
    assert max(sizes) <= 400 and len(sizes) > 15


@pytest.mark.parametrize("margin", [90.0, 7200.0])
def test_the_margin(table, tmp_path, memory, margin):
    """It has all rows that are near enough to a part, and only those around it."""
    catalog = torchhats.write(tmp_path / "stars", in_pieces(table), size=400, margin=margin)
    around = {(part.order, part.pixel): part for part in catalog.margin.parts}
    places = _sky.vectors(table["ra"].to_numpy(), table["dec"].to_numpy())
    finest, ids = table["_healpix_29"].to_numpy(), table["id"].to_numpy()
    some = 0
    for part in catalog.parts:
        is_in = finest >> 2 * (29 - part.order) == part.pixel
        far = torch.cdist(
            torch.tensor(places[~is_in]), torch.tensor(places[is_in]), compute_mode="donot_use_mm_for_euclid_dist"
        )
        # Near a star of the part, so near the part.
        near = ids[~is_in][far.min(1).values.numpy() < np.radians(margin / 3600)]
        edge = around.get((part.order, part.pixel))
        found = pq.read_table(edge.place)["id"].to_numpy() if edge else np.empty(0, int)
        assert np.isin(near, found).all() and not np.isin(found, ids[is_in]).any()
        some += len(near)
    assert some > 20
    assert float(catalog.margin.properties["hats_margin_threshold"]) == margin


def test_all_kinds_of_columns(tmp_path):
    random = np.random.default_rng(1)
    offsets = torch.tensor([0, 2, 2, 5])
    columns = {
        "ra": torch.tensor([10.0, 200, 300]),
        "dec": [1.0, -40, 80],
        "flux": random.normal(size=3).astype("f4"),
        "vector": random.normal(size=(3, 4)),
        "image": torch.arange(24, dtype=torch.float32).view(3, 2, 4),
        "name": ["a", "b", "ü"],
        "curve": Ragged({"time": torch.arange(5.0).double(), "band": list("grgri")}, offsets),
        "list": Ragged(torch.arange(5), offsets),
        "a.b": np.array([True, False, True]),
    }
    valid = {"flux": torch.tensor([True, False, True])}
    catalog = torchhats.write(tmp_path / "a", Batch(columns, valid))
    batch = catalog.read()
    order = [columns["name"].index(name) for name in batch["name"]]
    assert sorted(order) == [0, 1, 2]
    assert np.array_equal(batch["vector"], columns["vector"][order])
    assert torch.equal(batch["image"], columns["image"][order])
    assert batch.valid("flux").tolist() == [i != 1 for i in order]
    assert batch["a_b"].tolist() == [i != 1 for i in order]
    for i, at in enumerate(order):
        one, wanted = batch["curve"][i], columns["curve"][at]
        assert one["time"].tolist() == wanted["time"].tolist() and one["band"] == wanted["band"]
        assert batch["list"][i].tolist() == columns["list"][at].tolist()


def test_other_catalogs_as_rows(files, table, tmp_path):
    catalog = torchhats.open(files)
    some = catalog.cone(0, -10, 0.2)
    copy = torchhats.write(tmp_path / "copy", some, "near")
    assert copy.properties["obs_collection"] == "near" and copy.count() == some.count()
    pairs = some.crossmatch(copy, "copy", 100, neighbours=2, beyond=0.001)
    made = torchhats.write(tmp_path / "pairs", pairs)
    assert "copy_id" in made.schema.names and made.count() == pairs.count()
    one = sorted(zip(*(made.read(["id", "copy_id"])[name].tolist() for name in ("id", "copy_id"))))
    assert one == sorted(zip(*(pairs.read(["id", "copy.id"])[name].tolist() for name in ("id", "copy.id"))))
    batches = catalog.batches(500, ["id", "ra", "dec", "lightcurve"])
    again = torchhats.write(tmp_path / "again", batches, size=1000)
    names = ["id", "ra", "lightcurve"]
    assert again.table(names).sort_by("id").equals(table.select(names).sort_by("id").combine_chunks())


def test_pieces_with_other_types(tmp_path):
    """Some pieces have no values of a column at all, or no such column."""
    pieces = [
        pa.table({"ra": [1.0], "dec": [1.0], "x": pa.array([None], pa.float64()), "y": pa.nulls(1)}),
        pa.table({"ra": [2.0], "dec": [1.0], "x": [3.0], "y": ["a"], "z": [5]}),
    ]
    found = torchhats.write(tmp_path / "a", pieces).table(["ra", "x", "y", "z"]).sort_by("ra")
    assert found.to_pylist() == [{"ra": 1, "x": None, "y": None, "z": None}, {"ra": 2, "x": 3, "y": "a", "z": 5}]


def test_wrong_rows(tmp_path):
    good = {"ra": [1.0], "dec": [2.0]}
    for wrong, error in (
        ({"ra": [1.0], "dec": [91.0]}, ValueError),
        ({"ra": [1.0], "dec": [None]}, ValueError),
        ({"ra": [1.0]}, KeyError),
        ([], ValueError),
    ):
        with pytest.raises(error):
            torchhats.write(tmp_path / "a", wrong)
        assert not (tmp_path / "a").exists() or not any((tmp_path / "a").iterdir())
    torchhats.write(tmp_path / "a", good)
    with pytest.raises(FileExistsError):
        torchhats.write(tmp_path / "a", good)
    assert torchhats.write(tmp_path / "b", {"r": [1.0], "d": [2.0]}, ra="r", dec="d").cone(1, 2, 0.1).count() == 1


def test_hats_and_lsdb_read_it(table, tmp_path, monkeypatch):
    pytest.importorskip("lsdb")
    warnings.simplefilter("ignore")
    import dask
    import lsdb
    from hats.io.validation import is_valid_catalog

    rows = table.drop(["_healpix_29", "mag"])
    mine = torchhats.write(tmp_path / "stars", rows, size=700, margin=60.0, index="id")
    for folder in ("stars", "stars_60arcs", "stars_id"):
        assert is_valid_catalog(tmp_path / "stars" / folder, strict=folder != "stars_id")
    assert is_valid_catalog(tmp_path / "stars", strict=True)
    monkeypatch.setitem(dask.config.config, "scheduler", "threads")
    theirs = lsdb.open_catalog(tmp_path / "stars", columns=["id", "ra", "dec", "lightcurve"])
    frame = theirs.compute()
    assert sorted(frame["id"].tolist()) == list(range(table.num_rows))
    assert (
        frame["lightcurve"].iloc[0]["mag"].tolist()
        == rows.filter(pc.field("id") == int(frame["id"].iloc[0]))["lightcurve"][0].as_py()["mag"]
    )
    pairs = theirs.crossmatch(theirs, n_neighbors=2, radius_arcsec=60, suffixes=("", "_b"), suffix_method="all_columns")
    pairs = pairs.compute()
    batch = mine.crossmatch(mine, "b", 60, neighbours=2).read(["id", "b.id"])
    assert batch.rows > table.num_rows
    assert sorted(zip(pairs["id"], pairs["id_b"])) == sorted(zip(batch["id"].tolist(), batch["b.id"].tolist()))
    assert theirs.id_search(values={"id": 77}).compute()["id"].tolist() == [77]

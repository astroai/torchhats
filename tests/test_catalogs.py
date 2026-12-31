import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import torch
from torch.utils.data import DataLoader

import torchhats
from conftest import made_catalog
from torchhats import _sky

ROWS = 6000


def check(batches, table, names=("id", "parallax", "mag", "lightcurve", "name")):
    """Whether the batches have each row of the table once."""
    ids = torch.cat([batch["id"] for batch in batches]).numpy()
    wanted = table.sort_by("id")
    assert np.array_equal(np.sort(ids), wanted["id"].to_numpy())
    rows = wanted.take(pa.array(np.searchsorted(wanted["id"].to_numpy(), ids)))
    start = 0
    for batch in batches:
        part = rows.slice(start, batch.rows)
        start += batch.rows
        if "parallax" in names:
            is_there = part["parallax"].combine_chunks().is_valid().to_numpy(zero_copy_only=False)
            assert np.array_equal(batch.valid("parallax").numpy(), is_there)
            wanted = part["parallax"].to_numpy(zero_copy_only=False)
            assert np.array_equal(batch["parallax"].numpy(), wanted, equal_nan=True)
        if "mag" in names:
            assert [one.tolist() for one in (batch["mag"][i] for i in range(batch.rows))] == part["mag"].to_pylist()
        if "lightcurve" in names:
            for i in (0, batch.rows - 1):
                found = {name: values.tolist() for name, values in batch["lightcurve"][i].items()}
                assert found == part["lightcurve"][i].as_py()
        if "name" in names:
            assert batch["name"] == part["name"].to_pylist()


def test_all_rows_come_once(folder, table):
    catalog = torchhats.open(folder)
    assert catalog.schema.names == table.schema.names
    names = ["id", "name", "parallax", "mag", "lightcurve"]
    for how in ({}, {"shuffle": True}, {"shuffle": True, "mix": 1}, {"shuffle": True, "ahead": 0, "mix": 50}):
        batches = list(catalog.batches(128, names, **how))
        assert [batch.rows for batch in batches] == [128] * (ROWS // 128) + [ROWS % 128]
        assert list(batches[0]) == names
        check(batches, table)
    assert [batch.rows for batch in catalog.batches(128, ["id"], drop_last=True)] == [128] * (ROWS // 128)
    check([catalog.read(names)], table)


def test_the_order(folder):
    catalog = torchhats.open(folder / "stars")
    batches = catalog.batches(500, ["id"], shuffle=True, seed=3)

    def order():
        return torch.cat([batch["id"] for batch in batches]).tolist()

    first, second = order(), order()
    assert first != second and sorted(first) == sorted(second)
    batches.set_epoch(0)
    assert order() == first
    again = torch.cat([batch["id"] for batch in catalog.batches(500, ["id"], shuffle=True, seed=3)]).tolist()
    assert again == first


@pytest.mark.parametrize("workers", [0, 3])
def test_shares_and_workers(folder, table, workers):
    catalog = torchhats.open(folder)
    names = ["id", "parallax", "mag"]
    found = []
    for rank in range(2):
        batches = catalog.batches(100, names, shuffle=True, share=(rank, 2))
        context = "spawn" if workers else None
        found += list(DataLoader(batches, batch_size=None, num_workers=workers, multiprocessing_context=context))
    check(found, table, names)


def test_circles(folder, table):
    catalog = torchhats.open(folder)
    ra, dec, ids = (table[name].to_numpy() for name in ("ra", "dec", "id"))
    random = np.random.default_rng(1)
    circles = [(0, 90, 0.2), (359.98, -10, 0.03), (0.02, -10.01, 0.05), (10, 0, 0.0001), (0, 0, 180), (45, -90, 30)]
    circles += [(random.uniform(0, 360), random.uniform(-90, 90), 10 ** random.uniform(-3, 2)) for _ in range(60)]
    opened = 0
    for circle in circles:
        near = _sky.distances(_sky.vectors(ra, dec), _sky.vectors(*circle[:2])) <= np.radians(circle[2])
        some = catalog.cone(*circle)
        opened += len(some.parts)
        if some.parts:
            batch = some.read(["id", "mag"])
            assert list(batch) == ["id", "mag"]
            assert sorted(batch["id"].tolist()) == sorted(ids[near].tolist())
            assert sum(part.rows for part in some.batches(50, ["id"])) == near.sum()
        else:
            assert not near.any()
    assert opened < len(circles) * len(catalog.parts) / 2


def test_missing_values(folder, table):
    catalog = torchhats.open(folder)
    with pytest.raises(ValueError, match="count lacks some values"):
        catalog.read(["count"])
    batch = catalog.read(["id", "count"], fill={"count": -1})
    wanted = table.sort_by("id")["count"].to_pylist()
    for i, number, is_there in zip(batch["id"].tolist(), batch["count"].tolist(), batch.valid("count").tolist()):
        assert (number if is_there else None) == wanted[i]
        assert is_there or number == -1


def test_conditions_and_parts_of_columns(folder, table):
    catalog = torchhats.open(folder)
    where = (pc.field("parallax") > 1) & (pc.field("dec") < 0)
    wanted = table.filter(where)
    batch = catalog.read(["id", "lightcurve.mag"], where=where)
    assert list(batch) == ["id", "lightcurve"]
    assert list(batch["lightcurve"].values) == ["mag"]
    assert sorted(batch["id"].tolist()) == sorted(wanted["id"].to_pylist())
    assert catalog.read(["id"], where=pc.field("dec") > 100).rows == 0
    for wrong in ("nothing", "lightcurve.nothing"):
        with pytest.raises(KeyError, match="no column"):
            catalog.read([wrong])


def test_all_types_of_columns(tmp_path):
    columns = {
        "bool": pa.array([True, False, True]),
        "half": pa.array(np.array([1.5, 2, 3], "f2")),
        "unsigned": pa.array([1, 2, 2**64 - 1], pa.uint64()),
        "time": pa.array([1, 2, 3], pa.timestamp("us")),
        "day": pa.array([1, 2, 3], pa.date32()),
        "fixed": pa.array([[1.0, 2.0], [3.0, None], [5.0, 6.0]], pa.list_(pa.float32(), 2)),
        "kind": pa.array(["a", "b", "a"]).dictionary_encode(),
        "bytes": pa.array([b"1", b"", None]),
        "lists": pa.array([[1, 2], None, [3]], pa.large_list(pa.int8())),
        "points": pa.array([[{"x": 1, "y": 2.0}], [], [{"x": 3, "y": 4.0}]]),
        "texts": pa.array([["a"], [], ["b", "c"]]),
        "nothing": pa.nulls(3),
        "nothings": pa.array([[None], [], []]),
    }
    path = tmp_path / "a.parquet"
    pq.write_table(pa.table(columns), path)
    batch = torchhats.open(path).read()
    assert batch["bool"].tolist() == [True, False, True]
    assert batch["half"].dtype == torch.float16
    assert batch["unsigned"].tolist()[2] == 2**64 - 1
    assert batch["time"].tolist() == batch["day"].tolist() == [1, 2, 3]
    assert batch["fixed"].shape == (3, 2) and batch.valid("fixed").tolist() == [[True] * 2, [True, False], [True] * 2]
    assert batch.valid("time").all()
    assert batch["kind"] == ["a", "b", "a"] and batch["bytes"] == [b"1", b"", None]
    assert batch["lists"].offsets.tolist() == [0, 2, 2, 3] and batch["lists"].values.tolist() == [1, 2, 3]
    assert batch["points"].values["y"].tolist() == [2.0, 4.0]
    assert batch["texts"].values == ["a", "b", "c"]
    assert batch["nothing"].isnan().all() and not batch.valid("nothing").any()
    assert batch["nothings"].lengths.tolist() == [1, 0, 0] and batch["nothings"].values.isnan().all()
    pq.write_table(pa.table({"a": pa.array([[1, None]])}), path)
    with pytest.raises(ValueError, match="a lacks some values"):
        torchhats.open(path).read()


def test_plain_files_and_other_places(tmp_path, table):
    for i in range(3):
        pq.write_table(table.slice(i * 2000, 2000), tmp_path / f"{i}.parquet")
    files = [tmp_path / f"{i}.parquet" for i in range(3)]
    for source in (files, tmp_path / "*.parquet"):
        catalog = torchhats.open(source)
        assert len(catalog.parts) == 3
        check(list(catalog.batches(999, ["id", "parallax", "mag"], shuffle=True)), table, ["id", "parallax", "mag"])
    system = fsspec.filesystem("memory")
    system.pipe("/rows/a.parquet", files[0].read_bytes())
    check([torchhats.open("memory://rows/a.parquet").read(["id"])], table[:2000], ["id"])
    with pytest.raises(FileNotFoundError):
        torchhats.open(tmp_path)
    with pytest.raises(FileNotFoundError):
        torchhats.open(tmp_path / "nothing*.parquet")
    with pytest.raises(ValueError, match="HATS"):
        torchhats.open(files[0]).cone(0, 0, 1)


def test_a_file_with_the_columns(tmp_path, table):
    """Some have the names of folders as columns there, which are in no other file."""
    place = made_catalog(tmp_path, table) / "stars/dataset/_common_metadata"
    for more, wanted in ((None, table.schema), ("Norder", table.schema), ("new", None)):
        schema = table.schema if more is None else table.schema.append(pa.field(more, pa.uint8()))
        pq.write_metadata(schema, place)
        assert torchhats.open(tmp_path).schema.equals(wanted or schema)
    assert torchhats.open(tmp_path).cone(0, -10, 1).table(["id"]).num_rows
    place.write_bytes(b"nothing")
    assert torchhats.open(tmp_path).cone(0, -10, 1).table().schema.equals(table.schema)


@pytest.mark.parametrize("suffix", [".parquet", "/"])
def test_files_that_say_less_or_more_about_missing_values(tmp_path, table, suffix):
    """CDS and others write "not null" into each file that has all values, and other files do not have that."""
    root = made_catalog(tmp_path, table, suffix)
    for i, place in enumerate(sorted((root / "stars/dataset").rglob("*.parquet"))):
        rows = pq.read_table(place)
        if i % 2:
            fields = [field.with_nullable(rows[field.name].null_count > 0) for field in rows.schema]
            rows = rows.cast(pa.schema(fields))
        pq.write_table(rows.replace_schema_metadata({"file": str(i)}), place)
    catalog = torchhats.open(root)
    assert catalog.table().sort_by("id").equals(table.sort_by("id"))
    cone = catalog.cone(0, -10, 40)
    pairs = cone.crossmatch(catalog, "other", 60, neighbours=None, how="left").table(
        ["id", "name", "other.name", "other.id"]
    )
    assert pairs.filter(pc.field("id") == pc.field("other.id")).num_rows == cone.count()
    again = torchhats.write(tmp_path / "again", cone)
    assert again.table(table.column_names).sort_by("id").equals(cone.table().sort_by("id"))


def test_a_damaged_list_of_parts(tmp_path):
    (tmp_path / "hats.properties").write_text("hats_col_ra=ra\n")
    for text, message in (
        ("Norder,Npix\n0,1\n0,1\n", "come twice"),
        ("Norder,Npix\n1,5\n0,1\n", "come twice"),
        ("Norder,Npix\n0,12\n", "not there"),
        ("Norder,Npix\n30,12\n", "not there"),
        ("Norder,Npix\n0\n", "damaged"),
        ("Norder,Npix\n0,a\n", "damaged"),
        ("Order,Npix\n0,1\n", "damaged"),
    ):
        (tmp_path / "partition_info.csv").write_text(text)
        with pytest.raises(ValueError, match=message):
            torchhats.open(tmp_path)
    (tmp_path / "partition_info.csv").write_text("Norder, Npix, num_rows\n1, 3, 7\n0, 1, 5\n")
    assert [(part.order, part.pixel) for part in torchhats.open(tmp_path).parts] == [(1, 3), (0, 1)]
    (tmp_path / "partition_info.csv").unlink()
    with pytest.raises(FileNotFoundError, match="partition_info"):
        torchhats.open(tmp_path)


def test_an_error_in_the_thread_and_a_loop_that_ends_early(tmp_path, table):
    pq.write_table(table, tmp_path / "a.parquet", row_group_size=100)
    catalog = torchhats.open(tmp_path / "a.parquet")
    for i, _ in enumerate(catalog.batches(10, ["id"])):
        if i == 3:
            break
    data = bytearray((tmp_path / "a.parquet").read_bytes())
    (tmp_path / "a.parquet").write_bytes(data[: len(data) // 2])
    with pytest.raises((OSError, pa.ArrowInvalid)):
        list(catalog.batches(10, ["id"]))

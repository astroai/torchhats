import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import torch
from torch.utils.data import DataLoader

import torchhats
from torchhats import _sky

ROWS = 6000


def pixels(order, ra, dec):
    healpix = pytest.importorskip("cdshealpix.nested")
    from astropy.coordinates import Latitude, Longitude

    return healpix.lonlat_to_healpix(Longitude(ra, "deg"), Latitude(dec, "deg"), order).astype(np.int64)


@pytest.fixture(scope="module")
def table():
    """Stars all over the sky, with many near a pole and near one place, each with a light curve."""
    random = np.random.default_rng(0)
    ra = random.uniform(0, 360, ROWS)
    dec = np.degrees(np.arcsin(random.uniform(-1, 1, ROWS)))
    dec[:500] = random.uniform(89.5, 90, 500)
    ra[500:1500], dec[500:1500] = random.normal(359.99, 0.05, 1000) % 360, random.normal(-10, 0.05, 1000)
    lengths = random.integers(0, 40, ROWS)
    offsets = np.append(0, np.cumsum(lengths))
    time, mag = random.normal(size=offsets[-1]), random.normal(size=offsets[-1]).astype("f4")
    curves = [pa.ListArray.from_arrays(offsets.astype("i4"), pa.array(values)) for values in (time, mag)]
    is_missing = random.random(ROWS) < 0.1
    made = pa.table(
        {
            "_healpix_29": pixels(29, ra, dec),
            "id": np.arange(ROWS),
            "ra": ra,
            "dec": dec,
            "parallax": pa.array(random.normal(size=ROWS).astype("f4"), mask=is_missing),
            "count": pa.array(random.integers(0, 9, ROWS).astype("i2"), mask=is_missing),
            "name": [f"star {i}" for i in range(ROWS)],
            "mag": curves[1],
            "lightcurve": pa.StructArray.from_arrays(curves, ["time", "mag"]),
        }
    )
    return made.sort_by("_healpix_29")


@pytest.fixture(scope="module", params=[".parquet", "/"])
def folder(request, table, tmp_path_factory):
    root = tmp_path_factory.mktemp("sky")
    catalog = root / "stars"
    lines = ["Norder,Npix"]
    finest = table["_healpix_29"].to_numpy()
    for order, wanted in ((0, range(6)), (1, range(24, 48))):
        for pixel in wanted:
            rows = table.filter(pa.array(finest >> 2 * (29 - order) == pixel))
            if not len(rows):
                continue
            lines.append(f"{order},{pixel}")
            place = catalog / f"dataset/Norder={order}/Dir=0/Npix={pixel}"
            if request.param == "/":
                place.mkdir(parents=True)
                pq.write_table(rows[:100], place / "a.parquet", row_group_size=70)
                pq.write_table(rows[100:], place / "b.parquet", row_group_size=70)
            else:
                place.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(rows, f"{place}.parquet", row_group_size=70)
    (catalog / "partition_info.csv").write_text("\n".join(lines))
    text = f"#HATS catalog\nobs_collection=stars\nhats_col_ra=ra\nhats_col_dec=dec\nhats_npix_suffix={request.param}\n"
    (catalog / "hats.properties").write_text(text)
    (root / "collection.properties").write_text("#HATS Collection\nhats_primary_table_url=stars\n")
    return root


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


def test_ranges_never_lack_a_pixel():
    random = np.random.default_rng(2)
    for _ in range(300):
        order, radius = int(random.integers(0, 8)), 10 ** random.uniform(-7, 0.3)
        ra, dec = random.uniform(0, 360), np.degrees(np.arcsin(random.uniform(-1, 1)))
        center = _sky.vectors(ra, dec)
        # Places in the circle, and the pixels that they are in.
        places = center + random.normal(size=(200, 3)) * radius / 2
        places /= np.linalg.norm(places, axis=1)[:, None]
        places = places[_sky.distances(places, center) <= radius]
        finest = pixels(29, np.degrees(np.arctan2(places[:, 1], places[:, 0])), np.degrees(np.arcsin(places[:, 2])))
        for pixel in np.unique(finest >> 2 * (29 - order)):
            ranges = _sky.around(order, pixel, center, radius)
            mine = finest[finest >> 2 * (29 - order) == pixel]
            assert (((mine[:, None] >= ranges[:, 0]) & (mine[:, None] < ranges[:, 1])).any(1)).all()
            assert (np.diff(ranges.ravel()) > 0).all()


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


def test_ragged():
    lists = torchhats.Ragged(torch.arange(1, 7), torch.tensor([0, 2, 2, 6]))
    padded, is_there = lists.padded()
    assert padded.tolist() == [[1, 2, 0, 0], [0, 0, 0, 0], [3, 4, 5, 6]]
    assert is_there.sum(1).tolist() == [2, 0, 4] == lists.lengths.tolist()
    assert lists.padded(1, fill=-1)[0].tolist() == [[1], [-1], [3]]
    assert lists[1:][1].tolist() == [3, 4, 5, 6] == lists[-1].tolist()
    assert [part.tolist() for part in lists.to_nested().unbind()] == [[1, 2], [], [3, 4, 5, 6]]
    with pytest.raises(IndexError):
        lists[3]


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

"""Rows of some places, and of other conditions, against the same with NumPy."""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

import torchhats
from torchhats import _sky
from torchhats._read import File, Reader


def ids(catalog, name="id"):
    return sorted(catalog.read([name])[name].tolist())


def regions(random):
    for _ in range(4):
        ra, dec, size = random.uniform(0, 360), random.uniform(-85, 85), 10 ** random.uniform(-0.5, 1.8)
        yield _sky.Box((ra, ra + size), (max(dec - size, -90), min(dec + size, 90)))
        yield _sky.Polygon([(ra, dec), (ra + size / 2, dec), (ra + size / 3, min(dec + size / 2, 89))])
    yield _sky.Box((359.95, 0.02), (-10.05, -9.98))
    yield _sky.Box(dec=(89.7, 90))
    yield _sky.Box()
    yield _sky.Polygon([(0, 89.7), (90, 89.8), (180, 89.6), (270, 89.7)])
    yield _sky.Ranges(np.stack([random.integers(0, 12 << 58, 40)] * 2, -1) + [0, 1 << 52])
    yield _sky.Cone(359.99, -10, 0.03)


def test_regions(catalog, table, pages_only):
    ra, dec, known = (table[name].to_numpy() for name in ("ra", "dec", "id"))
    opened = 0
    for region in regions(np.random.default_rng(0)):
        some = catalog.search(region)
        wanted = np.sort(known[region.has(ra, dec)]).tolist()
        assert ids(some) == wanted
        assert some.count() == len(wanted) == some.read(["mag"]).rows
        opened += len(some.parts)
    assert opened < 30 * len(catalog.parts) / 3


def test_the_words_for_regions(catalog, table):
    ra, dec = table["ra"].to_numpy(), table["dec"].to_numpy()
    known = table["id"].to_numpy()
    assert ids(catalog.box((359, 1), (-11, -9))) == np.sort(known[_sky.Box((359, 1), (-11, -9)).has(ra, dec)]).tolist()
    corners = [(350, -20), (10, -20), (0, 10)]
    assert ids(catalog.polygon(corners)) == np.sort(known[_sky.Polygon(corners).has(ra, dec)]).tolist()
    finest = table["_healpix_29"].to_numpy()
    for order, pixels in ((0, [3]), (3, [17, 5, 600, 5]), (29, finest[[8, 3000]])):
        assert (
            ids(catalog.pixels(order, pixels)) == np.sort(known[np.isin(finest >> 2 * (29 - order), pixels)]).tolist()
        )
    with pytest.raises(ValueError, match="pixels from 0 to 47"):
        catalog.pixels(1, [48])
    # Two regions, and a condition too.
    both = catalog.cone(0, -10, 0.1).box((0, 1)).where(pc.field("dec") > -10)
    is_in = _sky.Cone(0, -10, 0.1).has(ra, dec) & (ra <= 1) & (dec > -10)
    assert is_in.sum() > 50 and ids(both) == np.sort(known[is_in]).tolist()
    assert both.count() == is_in.sum() and len(both.parts) < len(catalog.parts)


def test_a_moc(catalog, table):
    mocpy = pytest.importorskip("mocpy")
    moc = mocpy.MOC.from_string("1/0 3/70-90 200 7/9000")
    finest = table["_healpix_29"].to_numpy()
    ranges = moc.to_depth29_ranges.astype(np.int64)
    is_in = ((finest[:, None] >= ranges[:, 0]) & (finest[:, None] < ranges[:, 1])).any(1)
    assert is_in.sum() > 50
    assert ids(catalog.moc(moc)) == np.sort(table["id"].to_numpy()[is_in]).tolist()


def test_files_without_pixels_or_with_coarse_ones(tmp_path, table):
    """Some catalogs have no column with pixels, or one of another order."""
    for name, column, order in (("none", None, None), ("coarse", "_healpix_12", 12)):
        root = tmp_path / name
        place = root / "dataset/Norder=0/Dir=0/Npix=8.parquet"
        place.parent.mkdir(parents=True)
        finest = table["_healpix_29"].to_numpy()
        rows = table.filter(pa.array(finest >> 58 == 8)).drop(["_healpix_29"])
        text = "hats_col_ra=ra\nhats_col_dec=dec\n"
        if column:
            pixels = finest[finest >> 58 == 8] >> 2 * (29 - order)
            rows = rows.append_column(column, pa.array(pixels))
            text += f"hats_col_healpix={column}\nhats_col_healpix_order={order}\n"
        pq.write_table(rows, place, row_group_size=50)
        (root / "partition_info.csv").write_text("Norder,Npix\n0,8\n")
        (root / "hats.properties").write_text(text)
        catalog = torchhats.open(root)
        ra, dec, known = (rows[name].to_numpy() for name in ("ra", "dec", "id"))
        for region in (_sky.Cone(0, -10, 0.05), _sky.Ranges(_sky.ranges_of(5, [8200, 8900])), _sky.Box((350, 0))):
            if column and isinstance(region, _sky.Ranges):
                continue
            assert ids(catalog.search(region)) == np.sort(known[region.has(ra, dec)]).tolist()
        assert (
            ids(catalog.pixels(5, [8200, 8900, 8300]))
            == np.sort(known[np.isin(torchhats.pixels(5, ra, dec).numpy(), [8200, 8900, 8300])]).tolist()
        )


def test_groups_that_cannot_have_a_row_are_not_read(folder, table, monkeypatch):
    read = []
    known = File.read
    monkeypatch.setattr(File, "read", lambda self, group, *how: read.append(group) or known(self, group, *how))
    catalog = torchhats.open(folder)
    groups = sum(len(Reader(catalog._files, part, catalog._sky).units()) for part in catalog.parts)
    assert ids(catalog.where(pc.field("_healpix_29") == table["_healpix_29"][5000])) == [table["id"][5000].as_py()]
    assert len(read) <= 2 < groups / 10
    read.clear()
    assert catalog.cone(0, -10, 0.001).count() < 50 and len(read) < groups / 10


def test_conditions_of_many_kinds(catalog, table):
    for where in (
        pc.field("parallax").is_null(),
        pc.field("parallax") > 1,
        ~(pc.field("parallax") > 1),
        pc.field("name").isin(["star 1", "star 77"]),
        (pc.field("count") + 1 > pc.field("parallax") * 4) | (pc.field("id") < 10),
        pc.list_value_length(pc.field("mag")) > 35,
        pc.field("ra") > 400,
    ):
        wanted = table.filter(where).sort_by("id")
        some = catalog.where(where)
        found = some.table(["id", "name", "parallax", "mag"]).sort_by("id")
        assert found.equals(wanted.select(["id", "name", "parallax", "mag"]))
        assert some.count() == wanted.num_rows


def test_count_and_statistics(catalog, table):
    assert catalog.count() == table.num_rows
    assert catalog[2:4].count() == sum(catalog[i].count() for i in (2, 3)) < table.num_rows
    assert catalog.properties.get("hats_nrows") is None
    known = catalog.statistics()
    for name in ("id", "ra", "parallax", "count"):
        wanted = pc.min_max(table[name]).as_py()
        assert (known[name]["min"], known[name]["max"]) == (wanted["min"], wanted["max"])
        assert known[name]["missing"] == table[name].null_count and known[name]["values"] == table.num_rows
    assert list(catalog.statistics(["mag"])) == ["mag"]
    times = pc.list_flatten(pc.struct_field(table["lightcurve"], "time"))
    assert known["lightcurve.time"]["max"] == pc.max(times).as_py()


def test_catalogs_without_rows(catalog):
    none = catalog.where(pc.field("ra") > 400)
    batch = none.read()
    assert batch.rows == 0 and list(batch) == catalog.schema.names and batch["ra"].dtype.is_floating_point
    assert len(batch["mag"]) == 0 and list(none.batches(10)) == []
    assert none.table(["id"]).num_rows == 0 == none.count()
    # A place without any files, too.
    away = catalog.cone(0, -10, 1)[:0].box((0, 1))
    assert away.parts == [] and away.count() == 0 and list(away.batches(10)) == []
    assert list(away.read(["mag", "id"])) == ["mag", "id"] and away.table().schema.names == catalog.schema.names


def test_find(tmp_path, table):
    torchhats.write(tmp_path / "a", table.drop(["_healpix_29"]), size=500, index=["id", "name"])
    catalog = torchhats.open(tmp_path / "a")
    assert len(catalog.parts) > 10
    some = catalog.find("id", [5, 77, 5, 99_999])
    assert ids(some) == [5, 77] and len(some.parts) <= 2
    assert catalog.find("name", ["star 3"]).read(["id", "name"])["name"] == ["star 3"]
    assert catalog.find("id", np.array([5, 77])).where(pc.field("id") > 6).count() == 1
    assert catalog.find("id", [-5]).parts == [] and catalog.find("id", []).parts == []
    with pytest.raises(ValueError, match="no index of ra. There are some for id, name"):
        catalog.find("ra", [1])
    with pytest.raises(ValueError, match="no index of id. Without one"):
        torchhats.open(tmp_path / "a" / "a").find("id", [1])


def test_an_index_without_pixels(tmp_path, table):
    """The indexes of the pipelines before 2026 only say which part has a value."""
    made = torchhats.write(tmp_path / "a", table.drop(["_healpix_29"]), size=500, index="id")
    root = tmp_path / "a" / "a_id" / "dataset"
    (place,) = root.glob("index/*.parquet")
    found = []
    pq.write_table(pq.read_table(place).drop(["_healpix_29"]), place, metadata_collector=found)
    found[0].set_file_path("index/part.0.parquet")
    schema = pq.read_schema(place)
    pq.write_metadata(schema, root / "_metadata", metadata_collector=None)
    import io

    whole = io.BytesIO()
    pq.write_metadata(schema, whole, metadata_collector=found)
    (root / "_metadata").write_bytes(whole.getvalue())
    some = made.find("id", [5, 77])
    assert ids(some) == [5, 77] and len(some.parts) <= 2

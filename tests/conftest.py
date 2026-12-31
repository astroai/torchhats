import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import torchhats
from torchhats import _files

ROWS = 6000


def made_catalog(root, table, suffix=".parquet", **how):
    """A collection with the rows of a table that are in the first six large pixels, or in half of the rest."""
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
            if suffix == "/":
                place.mkdir(parents=True)
                pq.write_table(rows[:100], place / "a.parquet", **how)
                pq.write_table(rows[100:], place / "b.parquet", **how)
            else:
                place.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(rows, f"{place}{suffix}", **how)
    (catalog / "partition_info.csv").write_text("\n".join(lines))
    text = f"#HATS catalog\nobs_collection=stars\nhats_col_ra=ra\nhats_col_dec=dec\nhats_npix_suffix={suffix}\n"
    (catalog / "hats.properties").write_text(text)
    (root / "collection.properties").write_text("#HATS Collection\nhats_primary_table_url=stars\n")
    return root


@pytest.fixture(scope="session")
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
            "_healpix_29": torchhats.pixels(29, ra, dec).numpy(),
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


@pytest.fixture(scope="session")
def files(table, tmp_path_factory):
    return made_catalog(tmp_path_factory.mktemp("files"), table, row_group_size=70)


@pytest.fixture(scope="session")
def folders(table, tmp_path_factory):
    """Each part has two files."""
    return made_catalog(tmp_path_factory.mktemp("folders"), table, "/", row_group_size=70)


@pytest.fixture(params=["files", "folders"])
def folder(request):
    return request.getfixturevalue(request.param)


@pytest.fixture(scope="session")
def paged(table, tmp_path_factory):
    """The same rows in one group for each file, with an index of small pages."""
    how = {"write_page_index": True, "data_page_size": 300, "write_batch_size": 20}
    return made_catalog(tmp_path_factory.mktemp("paged"), table, **how)


@pytest.fixture(params=["files", "folders", "paged"])
def catalog(request):
    return torchhats.open(request.getfixturevalue(request.param))


@pytest.fixture
def pages_only(monkeypatch):
    """Single pages are read even if the whole column is small."""
    monkeypatch.setattr(_files.Near, "small", 0)
    monkeypatch.setattr(_files.Far, "small", 0)

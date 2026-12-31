"""Pairs of two catalogs, against all distances between their rows."""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import torch

import torchhats
from torchhats import _pairs, _sky
from torchhats._read import File


@pytest.fixture(scope="module")
def others(table):
    """Several measurements near most of the stars, with their number, and some other places."""
    random = np.random.default_rng(5)
    of = random.integers(0, table.num_rows, 9000)
    near = _sky.vectors(table["ra"].to_numpy()[of], table["dec"].to_numpy()[of])
    x, y, z = (near + random.normal(size=near.shape) * 2e-5).T
    lengths = np.append(0, np.cumsum(random.integers(0, 5, 9000)))
    return pa.table(
        {
            "ra": np.degrees(np.arctan2(y, x)) % 360,
            "dec": np.degrees(np.arctan2(z, np.hypot(x, y))),
            "number": np.arange(9000),
            "star": table["id"].to_numpy()[of],
            "mag": pa.array(random.normal(size=9000), mask=random.random(9000) < 0.1),
            "text": [f"m{i}" for i in range(9000)],
            "curve": pa.ListArray.from_arrays(lengths.astype("i4"), pa.array(random.normal(size=lengths[-1]))),
        }
    )


@pytest.fixture(scope="module", params=["margin", "no margin", "one file"])
def right(request, others, tmp_path_factory):
    margin = {"margin": 10.0, "no margin": None, "one file": 30.0}[request.param]
    size = 10_000 if request.param == "one file" else 150
    return torchhats.write(tmp_path_factory.mktemp("other") / "other", others, size=size, margin=margin)


@pytest.fixture
def left(files):
    return torchhats.open(files)


@pytest.fixture(scope="module")
def distances(table, others):
    """From each star to each measurement, in arcseconds, by their numbers."""
    stars = table.sort_by("id")
    here, there = (_sky.vectors(one["ra"].to_numpy(), one["dec"].to_numpy()) for one in (stars, others))
    far = torch.cdist(torch.tensor(here), torch.tensor(there), compute_mode="donot_use_mm_for_euclid_dist").numpy()
    return np.degrees(2 * np.arcsin(far.clip(max=2) / 2)) * 3600


def known(distances, arcsec, neighbours, beyond=0.0):
    found = {}
    for i in np.flatnonzero((distances <= arcsec).any(1)):
        some = np.flatnonzero((distances[i] <= arcsec) & (distances[i] > beyond))
        for j in some[np.argsort(distances[i, some], kind="stable")][:neighbours]:
            found[int(i), int(j)] = distances[i, j]
    return found


FILL = {"id": -1, "number": -1, "other.number": -1}


def pairs_in(batch, name="other"):
    arcsec = batch[f"{name}._dist_arcsec"].tolist()
    return dict(zip(zip(batch["id"].tolist(), batch[f"{name}.number"].tolist()), arcsec))


@pytest.mark.parametrize("arcsec, neighbours, beyond", [(1, 1, 0), (8, 3, 0), (10, None, 2), (60, None, 0)])
def test_crossmatch(left, right, distances, arcsec, neighbours, beyond):
    wanted = known(distances, arcsec, neighbours, beyond)
    pairs = left.crossmatch(right, "other", arcsec, neighbours=neighbours, beyond=beyond)
    batch = pairs.read(["id", "other.number", "other._dist_arcsec"])
    found = pairs_in(batch)
    assert len(wanted) > 30 and batch.rows == len(found) == pairs.count()
    assert found.keys() == wanted.keys()
    assert np.allclose([found[pair] for pair in wanted], list(wanted.values()), atol=1e-7)
    # In batches of any size, too.
    batches = list(pairs.batches(64, ["id", "other.number", "other._dist_arcsec"], shuffle=True))
    assert {pair for some in batches for pair in pairs_in(some)} == wanted.keys()
    assert sum(some.rows for some in batches) == len(wanted)


def test_all_columns_belong_to_their_rows(left, right, table, others):
    pairs = left.crossmatch(right, "other", 10, neighbours=2)
    batch = pairs.read(fill={"count": -1})
    assert list(batch) == pairs.schema.names
    assert list(batch)[-1] == "other._dist_arcsec" and "other.curve" in batch and "lightcurve" in batch
    stars, rows = batch["id"].tolist(), batch["other.number"].tolist()
    here, there = table.sort_by("id").take(stars), others.take(rows)
    assert batch["name"] == here["name"].to_pylist() and batch["other.text"] == there["text"].to_pylist()
    assert batch.valid("other.mag").tolist() == there["mag"].is_valid().to_pylist()
    assert np.array_equal(batch["other.mag"], there["mag"].to_numpy(), equal_nan=True)
    assert [batch["other.curve"][i].tolist() for i in range(batch.rows)] == there["curve"].to_pylist()
    assert [batch["mag"][i].tolist() for i in range(batch.rows)] == here["mag"].to_pylist()
    # The order in which one asks for them.
    names = ["other.mag", "id", "other._dist_arcsec", "lightcurve.time"]
    some = pairs.read(names)
    assert list(some) == ["other.mag", "id", "other._dist_arcsec", "lightcurve"]
    assert list(some["lightcurve"].values) == ["time"] and some["id"].tolist() == stars
    assert pairs.read(["name"])["name"] == batch["name"]
    for wrong in ("other.nothing", "nothing", "other"):
        with pytest.raises(KeyError, match="no column"):
            pairs.read([wrong])


def test_rows_without_a_neighbour(left, right, table, distances):
    wanted = known(distances, 3, 1)
    batch = left.crossmatch(right, "other", 3, how="left").read(
        ["id", "other.number", "other.text", "other.curve", "other._dist_arcsec"], fill={"other.number": -1}
    )
    assert sorted(batch["id"].tolist()) == list(range(table.num_rows))
    found = {pair: far for pair, far in pairs_in(batch).items() if pair[1] >= 0}
    assert found.keys() == wanted.keys()
    is_alone = ~batch.valid("other.number")
    assert is_alone.sum() == table.num_rows - len(wanted)
    assert torch.equal(batch["other._dist_arcsec"].isnan(), is_alone)
    i = is_alone.nonzero()[0].item()
    assert batch["other.text"][i] is None and len(batch["other.curve"][i]) == 0


@pytest.mark.parametrize("how", ["inner", "left"])
def test_all_neighbours_as_lists(left, right, distances, how, table):
    wanted = known(distances, 10, None)
    pairs = left.crossmatch(right, "other", 10, neighbours=None, how=how, lists=True)
    names = ["id", "other.number", "other._dist_arcsec", "other.text"]
    batch = pairs.read(names)
    lists = {}
    for star, number in wanted:
        lists.setdefault(star, []).append(number)
    found = {star: batch["other.number"][i].tolist() for i, star in enumerate(batch["id"].tolist())}
    assert batch.rows == pairs.count() == (len(lists) if how == "inner" else table.num_rows)
    assert {star: some for star, some in found.items() if some} == lists
    nearest = batch["other._dist_arcsec"].reduce("min")
    i = next(i for i, star in enumerate(batch["id"].tolist()) if len(lists.get(star, ())) > 1)
    assert nearest[i].item() == pytest.approx(wanted[batch["id"][i].item(), lists[batch["id"][i].item()][0]], abs=1e-7)
    assert batch["other.text"][i] == [f"m{number}" for number in lists[batch["id"][i].item()]]
    some = pairs.where(pc.list_value_length(pc.field("other.number")) > 1).read(names)
    assert sorted(some["id"].tolist()) == sorted(star for star, numbers in lists.items() if len(numbers) > 1)


def test_some_of_the_pairs(left, right, distances, table, others):
    wanted = known(distances, 10, None)
    ra, dec = (table.sort_by("id")[name].to_numpy() for name in ("ra", "dec"))
    pairs = left.crossmatch(right, "other", 10, neighbours=None)
    names = ["id", "other.number", "other._dist_arcsec"]
    some = pairs.cone(0, -10, 0.1)
    is_in = _sky.Cone(0, -10, 0.1).has(ra, dec)
    assert pairs_in(some.read(names)).keys() == {pair for pair in wanted if is_in[pair[0]]}
    assert len(some.parts) < len(pairs.parts)
    where = (pc.field("other._dist_arcsec") > 3) & (pc.field("other.mag") > pc.field("parallax"))
    parallax, mag = table.sort_by("id")["parallax"].to_numpy(), others["mag"].to_numpy()
    found = pairs_in(some.where(where).read(names))
    assert found.keys() == {
        pair for pair, far in wanted.items() if is_in[pair[0]] and far > 3 and mag[pair[1]] > parallax[pair[0]]
    }
    assert len(found) == some.where(where).count() > 0
    # Conditions on each catalog count before the search for neighbours.
    bright = right.where(pc.field("mag") > 0)
    found = pairs_in(left.where(pc.field("id") < 3000).crossmatch(bright, "other", 10).read(names))
    is_bright = np.nan_to_num(mag, nan=-1) > 0
    assert found.keys() == known(np.where(is_bright, distances, np.inf)[:3000], 10, 1).keys()
    assert found.keys() != {pair for pair in known(distances, 10, 1) if is_bright[pair[1]] and pair[0] < 3000}


def test_join(left, right, distances, table, others):
    star = others["star"].to_numpy()
    wanted = {(int(one), i): distances[one, i] for i, one in enumerate(star) if distances[one, i] <= 10}
    pairs = left.join(right, "other", ("id", "star"))
    found = pairs_in(pairs.read(["id", "other.number", "other._dist_arcsec"]))
    there = set(left.read(["id"])["id"].tolist())
    wanted = {pair: arcsec for pair, arcsec in wanted.items() if pair[0] in there}
    assert len(wanted) > 1000 and wanted.keys() == found.keys()
    assert np.allclose([found[pair] for pair in wanted], list(wanted.values()), atol=1e-7)
    everything = left.join(right, "other", ("id", "star"), arcsec=60, how="left", lists=True).read(
        ["id", "other.number"]
    )
    counts = np.bincount(star, minlength=table.num_rows)
    assert everything["other.number"].lengths.tolist() == counts[everything["id"]].tolist()


@pytest.mark.parametrize("kind", [pa.int64(), pa.float64(), pa.string(), pa.large_string()])
def test_join_by_missing_and_large_values(tmp_path, kind):
    """No value is not the same as no value, and numbers beyond 2**53 stay apart."""
    first = 100 if kind == pa.float64() else 5870536848431465216
    rows = {"ra": np.full(6, 10.0), "dec": np.full(6, 20.0), "number": np.arange(6)}
    one = [first, first + 1, None, first + 2, None, first + 4]
    other = [first + 1, None, first + 2, first + 2, first + 3, None]
    left, right = (
        torchhats.write(tmp_path / name, rows | {"star": pa.array(some, pa.int64()).cast(kind)})
        for name, some in (("one", one), ("other", other))
    )
    found = left.join(right, "other", "star").read(["number", "other.number"])
    assert sorted(zip(*(found[name].tolist() for name in found))) == [(1, 0), (3, 2), (3, 3)]
    found = left.join(right, "other", "star", how="left").read(["number", "other.number"], fill={"other.number": -1})
    wanted = [(0, -1), (1, 0), (2, -1), (3, 2), (3, 3), (4, -1), (5, -1)]
    assert sorted(zip(*(found[name].tolist() for name in found))) == wanted


def test_join_by_different_types(tmp_path):
    rows = {"ra": np.full(3, 10.0), "dec": np.full(3, 20.0), "number": np.arange(3)}
    left = torchhats.write(tmp_path / "one", rows | {"star": np.array([5, 6, 7], "i4")})
    right = torchhats.write(tmp_path / "other", rows | {"star": np.array([7, 5, 8], "i8")})
    found = left.join(right, "other", "star").read(["number", "other.number"])
    assert sorted(zip(*(found[name].tolist() for name in found))) == [(0, 1), (2, 0)]
    texts = torchhats.write(tmp_path / "texts", rows | {"star": ["5", "6", "7"]})
    with pytest.raises(TypeError, match="star"):
        left.join(texts, "other", "star").read(["number"])


def test_three_catalogs(left, right, distances):
    pairs = left.crossmatch(right, "one", 3).crossmatch(right, "two", 10, neighbours=None)
    batch = pairs.read(["id", "one.number", "two.number"])
    one, two = known(distances, 3, 1), known(distances, 10, None)
    wanted = {(star, first, second) for star, first in one for other, second in two if other == star}
    assert set(zip(*(batch[name].tolist() for name in batch))) == wanted


def test_pairs_as_the_second_catalog(left, right, distances):
    """Pairs of measurements and stars, and of those with the other stars around the measurements."""
    pairs = right.crossmatch(left, "star", 3)
    batch = left.crossmatch(pairs, "one", 10, neighbours=None).read(
        ["id", "one.number", "one.star.id", "one.star.lightcurve.mag", "one._dist_arcsec", "one.star._dist_arcsec"]
    )
    nearest = {number: star for number, star in known(distances.T, 3, 1)}
    found = list(zip(*(batch[name].tolist() for name in ("id", "one.number", "one.star.id"))))
    wanted = {(star, number, nearest[number]) for star, number in known(distances, 10, None) if number in nearest}
    assert len(found) == len(wanted) and set(found) == wanted
    curves = left.read(["id", "lightcurve.mag"])
    curves = dict(zip(curves["id"].tolist(), curves["lightcurve"].lengths.tolist()))
    assert [curves[star] for _, _, star in found] == batch["one.star.lightcurve"].lengths.tolist()


@pytest.mark.parametrize("neighbours", [1, 2, None])
def test_rows_of_both_without_a_partner(left, right, table, others, distances, neighbours):
    pairs = left.crossmatch(right, "other", 5, neighbours=neighbours, how="outer")
    batch = pairs.read(["id", "other.number", "_ra", "_dec", "other._dist_arcsec", "_healpix_29"], fill=FILL)
    found = sorted(zip(batch["id"].tolist(), batch["other.number"].tolist()))
    wanted = known(distances, 5, neighbours)
    alone = [(star, -1) for star in set(range(len(distances))) - {star for star, _ in wanted}]
    alone += [(-1, number) for number in set(range(distances.shape[1])) - {number for _, number in wanted}]
    # The catalog of stars has no rows in some parts of the sky.
    there = set(left.read(["id"])["id"].tolist())
    wanted = sorted(
        [*(pair for pair in wanted if pair[0] in there), *(pair for pair in alone if pair[0] in {-1, *there})]
    )
    nobody = {number for _, number in wanted}
    wanted = sorted([*wanted, *((-1, number) for number in range(distances.shape[1]) if number not in nobody)])
    assert found == wanted
    assert torch.equal(batch["_healpix_29"], torchhats.pixels(29, batch["_ra"], batch["_dec"]))
    stars = table.sort_by("id")["ra"].to_numpy()
    places = np.where(batch["id"] >= 0, stars[batch["id"]], others["ra"].to_numpy()[batch["other.number"]])
    assert np.array_equal(batch["_ra"], places)
    assert pairs.count() == len(found)


def test_what_can_follow_an_outer_join(left, right, table, others):
    pairs = left.join(right, "other", ("id", "star"), how="outer")
    everything = pairs.table(
        ["id", "parallax", "_ra", "_dec", "other.number", "other.mag", "lightcurve", "other.curve"]
    )
    names = ["id", "other.number"]
    order = [(name, "ascending") for name in names]
    is_in = _sky.Cone(0, -10, 0.1).has(everything["_ra"].to_numpy(), everything["_dec"].to_numpy())
    assert 100 < is_in.sum() < len(is_in) and everything["id"].null_count > 100
    cone = pairs.cone(0, -10, 0.1)
    assert cone.table(names).sort_by(order) == everything.filter(is_in).select(names).sort_by(order)
    # Conditions with columns of one catalog, of both, and of what is missing.
    for where in (
        pc.field("parallax") > 0,
        pc.field("other.mag") > 0,
        (pc.field("other.mag") > 0) | (pc.field("parallax") > 0),
        pc.field("id").is_null(),
        pc.field("other.number").is_null(),
        pc.field("_dec") > 0,
    ):
        some = pairs.table(names, where=where).sort_by(order)
        assert some.num_rows and some == everything.filter(where).select(names).sort_by(order)
    batches = list(pairs.batches(500, names, shuffle=True, fill=FILL))
    assert sum(batch.rows for batch in batches) == everything.num_rows
    batch = pairs.read(["id", "lightcurve", "other.curve"], fill=FILL)
    assert not batch["lightcurve"].lengths[batch["id"] < 0].any()


def test_alone_in_units_of_any_size(others, tmp_path, monkeypatch):
    """Many rows at the same places, of which each gets one, whatever is read together."""
    twice = pa.concat_tables([others, others.set_column(2, "number", pa.array(np.arange(9000, 18000)))])
    catalog = torchhats.write(tmp_path / "twice", twice, size=700, margin=10.0)
    found = []
    for together in (1, 1 << 18):
        monkeypatch.setattr(_pairs, "_TOGETHER", together)
        pairs = catalog.crossmatch(catalog, "other", 5, beyond=0.01, how="outer")
        found.append(pairs.read(["number", "other.number"], fill=FILL))
    assert len({tuple(sorted(zip(*(one[name].tolist() for name in one)))) for one in found}) == 1
    numbers = found[0]["other.number"]
    assert set(numbers.tolist()) == set(range(-1, 18000))
    assert (numbers.unique(return_counts=True)[1][1:] >= 1).all()


def test_edges_come_from_the_margin(others, tmp_path, monkeypatch):
    """A margin is much smaller than the files around a part, so those are not opened."""
    opened = []
    known = File.__init__
    monkeypatch.setattr(File, "__init__", lambda self, *how: opened.append(how[1]) or known(self, *how))
    catalog = torchhats.write(tmp_path / "other", others, size=150, margin=10.0)
    part = catalog.parts[20]
    for arcsec, is_enough in ((8, True), (12, False)):
        opened.clear()
        pairs = catalog.crossmatch(catalog, "again", arcsec, neighbours=None)
        assert pairs._with(parts=[part]).count() > 0
        around = [place for place in opened if place != part.place]
        assert opened.count(part.place) == 2
        assert all("other_10arcs" in place for place in around) if is_enough else around


def test_the_same_pairs_in_units_of_any_size(others, tmp_path, monkeypatch):
    """Also if the second catalog has only some of its parts, of which the margin knows more."""
    catalog = torchhats.write(tmp_path / "other", others, size=400, margin=60.0)
    for right in (catalog, catalog[::2]):
        found = set()
        for together in (1, 500, 1 << 18):
            monkeypatch.setattr(_pairs, "_TOGETHER", together)
            batch = catalog.crossmatch(right, "b", 50, neighbours=None).read(["number", "b.number", "b._dist_arcsec"])
            found.add(tuple(sorted(zip(*(batch[name].tolist() for name in batch)))))
        assert len(found) == 1 and len(next(iter(found))) > 2000


@pytest.mark.parametrize("seed", range(3))
def test_a_second_catalog_with_holes(left, right, table, others, distances, seed):
    """Stars just outside of the parts of the second catalog have neighbours in them."""
    some = right[slice(seed, None, 3)] if seed else right[:5]
    numbers = some.read(["number"])["number"].numpy()
    far = np.full_like(distances, np.inf)
    far[:, numbers] = distances[:, numbers]
    for arcsec in (8, 3600):
        wanted = known(far, arcsec, 2)
        pairs = left.crossmatch(some, "other", arcsec, neighbours=2)
        found = pairs_in(pairs.read(["id", "other.number", "other._dist_arcsec"]))
        assert found.keys() == wanted.keys() and len(found) > 100
        every = left.crossmatch(some, "other", arcsec, how="left").read(["id"])
        assert every.rows == table.num_rows


def _is_near(others):
    return pa.array(_sky.Cone(0, -10, 0.05).has(others["ra"].to_numpy(), others["dec"].to_numpy()))


def test_a_small_second_catalog_opens_few_files(left, others, tmp_path, monkeypatch):
    small = torchhats.write(tmp_path / "small", others.filter(_is_near(others)))
    opened = []
    known = File.__init__
    monkeypatch.setattr(File, "__init__", lambda self, *how: opened.append(how[1]) or known(self, *how))
    pairs = left.crossmatch(small, "small", 10)
    assert pairs.count() > 300
    # The parts of the first catalog that are near, and not all 30.
    assert len(pairs.parts) <= 4 and len(set(opened)) < 10
    assert len(left.crossmatch(small, "small", 10, how="left").parts) == 30


def test_wrong_pairs(left, right, tmp_path, table):
    with pytest.raises(ValueError, match="inner"):
        left.crossmatch(right, "other", how="right")
    with pytest.raises(ValueError, match="lists"):
        left.crossmatch(right, "other", how="outer", lists=True)
    with pytest.raises(ValueError, match="two parts called other"):
        left.crossmatch(right, "other").crossmatch(right, "other")
    with pytest.raises(ValueError):
        left.crossmatch(right, "other", 0)
    pq.write_table(table, tmp_path / "a.parquet")
    with pytest.raises(ValueError, match="only catalogs of HATS"):
        torchhats.open(tmp_path / "a.parquet").crossmatch(right, "other")


def test_catalogs_without_pairs(left, right):
    nobody = left.cone(200, 80, 0.0001)
    for pairs in (
        nobody.crossmatch(right, "other"),
        nobody[:0].crossmatch(right, "other"),
        left.crossmatch(right[:0], "other"),
        left.crossmatch(right.where(pc.field("ra") > 400), "other", lists=True),
        left.crossmatch(right[:0], "other", lists=True)[:0],
    ):
        assert pairs.count() == 0 and list(pairs.batches(10, ["id"])) == []
        batch = pairs.read(["id", "other.mag", "other._dist_arcsec"])
        assert batch.rows == 0 and list(batch) == ["id", "other.mag", "other._dist_arcsec"]
        assert pairs.table().schema.names == pairs.schema.names
    alone = left.crossmatch(right[:0], "other", how="left").read(["id", "other.mag"])
    assert alone.rows == left.count() and not alone.valid("other.mag").any()

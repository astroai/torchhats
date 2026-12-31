"""Several catalogs as one, and columns that are in catalogs of their own."""

import pickle

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
import torch

import torchhats
from conftest import made_catalog
from torchhats import _sky


def sorted_rows(table, *names):
    return table.select(names).sort_by([(name, "ascending") for name in names])


@pytest.fixture(scope="module")
def survey():
    """Another survey, whose columns have other names and types."""
    random = np.random.default_rng(3)
    ra, dec = random.normal(0.2, 0.3, 3000) % 360, random.normal(-10, 0.3, 3000)
    curves = [
        pa.array([[float(i)] * (i % 4) for i in range(3000)], pa.list_(pa.float64())),
        pa.array([[i] * (i % 4) for i in range(3000)], pa.list_(pa.int16())),
    ]
    return pa.table(
        {
            "number": np.arange(10_000, 13_000, dtype="i4"),
            "alpha": ra,
            "delta": dec,
            "count": pa.array(random.integers(0, 1 << 40, 3000), mask=random.random(3000) < 0.1),
            "colour": random.normal(size=3000),
            "lightcurve": pa.StructArray.from_arrays(curves, ["time", "err"]),
        }
    )


@pytest.fixture(scope="module")
def both(files, survey, tmp_path_factory):
    path = tmp_path_factory.mktemp("survey") / "survey"
    other = torchhats.write(path, survey, ra="alpha", dec="delta", size=500, index="number")
    names = {"number": "id", "alpha": "ra", "delta": "dec"}
    return (
        torchhats.open(files),
        other.rename(names),
        survey.rename_columns([names.get(n, n) for n in survey.column_names]),
    )


def test_rename(both):
    _, other, survey = both
    assert other.schema.names == ["_healpix_29", *survey.column_names]
    names = ["id", "ra", "dec", "colour"]
    assert sorted_rows(other.table(), *names) == sorted_rows(survey, *names)
    is_in = _sky.Cone(0.2, -10, 0.2).has(survey["ra"].to_numpy(), survey["dec"].to_numpy())
    cone = other.cone(0.2, -10, 0.2)
    assert sorted_rows(cone.table(["id"]), "id") == sorted_rows(survey.filter(is_in), "id")
    for where in (
        pc.field("id") < 10_100,
        pc.field("colour") > 0,
        (pc.field("colour") > 0) & (pc.field("id") < 10_100),
    ):
        assert sorted_rows(cone.table(["id"], where=where), "id") == sorted_rows(
            survey.filter(is_in).filter(where), "id"
        )
    assert sorted(other.find("id", [10_007, 12_999]).read(["id"])["id"].tolist()) == [10_007, 12_999]
    assert other.count() == 3000 and other.margin.properties["hats_margin_threshold"] == "10.0"
    assert other.margin.schema.names == other.schema.names
    assert other.statistics(["id"]) == {"id": {"min": 10_000, "max": 12_999, "missing": 0, "values": 3000}}
    assert list(other.statistics(["lightcurve.err"])) == ["lightcurve.err"]
    again = other.rename({"id": "x"}).rename({"x": "y"})
    assert sorted(again.read(["y"])["y"].tolist()) == list(range(10_000, 13_000))
    with pytest.raises(KeyError, match="no column nothing"):
        other.rename({"nothing": "x"}).read()
    with pytest.raises(ValueError, match="same name"):
        other.rename({"id": "ra"}).read()


def test_concat(both, table):
    one, other, survey = both
    whole = torchhats.concat([one, other])
    assert whole.schema.field("count").type == pa.int64() and whole.schema.field("id").type == pa.int64()
    assert [field.name for field in whole.schema.field("lightcurve").type] == ["time", "mag", "err"]
    first = one.table(["id"]).num_rows
    batch = whole.read(
        ["id", "ra", "parallax", "colour", "count", "name", "lightcurve"], fill={"count": -1, "lightcurve.err": -9}
    )
    ids = batch["id"]
    assert (
        batch.rows == first + 3000 == whole.count() and (ids[:first] < 10_000).all() and (ids[first:] >= 10_000).all()
    )
    assert batch["parallax"][first:].isnan().all() and batch["colour"][:first].isnan().all()
    assert batch["name"][first:] == [None] * 3000 and batch["name"][0] == f"star {int(ids[0])}"
    curves = batch["lightcurve"]
    assert (curves.values["err"][: curves.offsets[first]] == -9).all()
    assert curves.lengths[first:].tolist() == (ids[first:] % 4).tolist()
    entries = torch.arange(len(ids)).repeat_interleave(curves.lengths)[curves.offsets[first] :]
    assert torch.equal(curves.values["err"][curves.offsets[first] :].long(), (ids[entries] - 10_000).short().long())
    assert curves.values["mag"][curves.offsets[first] :].isnan().all()
    known = pa.concat_tables(
        [
            table.select(["id", "ra", "dec"]).filter(pc.field("id").isin(ids[:first].numpy())),
            survey.select(["id", "ra", "dec"]),
        ],
        promote_options="permissive",
    )
    assert sorted_rows(whole.table(["id", "ra"]), "id", "ra") == sorted_rows(known, "id", "ra")
    # Searches, and conditions with columns that one of them does not have.
    is_in = _sky.Cone(0, -10, 0.2).has(known["ra"].to_numpy(), known["dec"].to_numpy())
    assert sorted_rows(whole.cone(0, -10, 0.2).table(["id"]), "id") == sorted_rows(known.filter(is_in), "id")
    everything = whole.table(["id", "parallax", "colour", "count"])
    for where in (
        pc.field("parallax") > 1,
        pc.field("colour").is_null() & (pc.field("id") < 100),
        (pc.field("colour") > 1) | (pc.field("parallax") > 1),
        pc.field("count") > 5,
    ):
        found = whole.table(["id"], where=where)
        assert found.num_rows and sorted_rows(found, "id") == sorted_rows(everything.filter(where), "id")
    assert sorted(whole.where(pc.field("parallax") > 1).cone(0, -10, 1).read(["id"])["id"].tolist()) == sorted(
        one.where(pc.field("parallax") > 1).cone(0, -10, 1).read(["id"])["id"].tolist()
    )
    known = whole.statistics(["id", "colour"])
    assert known["id"]["min"] == int(ids.min()) and known["id"]["max"] == 12_999 and known["colour"]["values"] == 3000


def test_batches_of_several_catalogs(both):
    one, other, _ = both
    whole = torchhats.concat([one, other])
    ids = sorted(whole.read(["id"])["id"].tolist())
    batches = whole.batches(700, ["id"], shuffle=True, seed=1)
    epochs = [torch.cat([batch["id"] for batch in batches]).tolist() for _ in range(2)]
    assert epochs[0] != epochs[1] and all(sorted(epoch) == ids for epoch in epochs)
    parts = [
        torch.cat([b["id"] for b in whole.batches(700, ["id"], share=(rank, 3), even=True)]).tolist()
        for rank in range(3)
    ]
    assert len({len(part) for part in parts}) == 1 and len(set(sum(parts, []))) == 3 * (len(ids) // 3)
    assert (
        pickle.loads(pickle.dumps(whole.where(pc.field("colour") > 0))).count()
        == whole.where(pc.field("colour") > 0).count()
    )
    assert whole[:2].count() == one[:2].count() and whole[-1:].cone(0, -10, 5).parts[0].part.order is not None


def test_pairs_with_several_catalogs(both, tmp_path):
    """On either side, they have the pairs that each of them has."""
    one, other, _ = both
    whole = torchhats.concat([one, other])
    third = torchhats.open(one._collection)
    names = ["id", "other.id"]
    found = whole.crossmatch(third, "other", 60, neighbours=None).table(names)
    wanted = [each.crossmatch(third, "other", 60, neighbours=None).table(names) for each in (one, other)]
    wanted = pa.concat_tables(wanted, promote_options="permissive")
    assert found.num_rows > 6500 and sorted_rows(found, *names) == sorted_rows(wanted, *names)
    turned = third.crossmatch(whole, "other", 60, neighbours=None).table(names).rename_columns(names[::-1])
    assert sorted_rows(turned, *names) == sorted_rows(found, *names)
    alone = whole.crossmatch(third.cone(0, -10, 0.1), "other", 5, how="outer").table(names)
    assert set(alone["id"].to_pylist()) == set(whole.read(["id"])["id"].tolist())
    alone = third.cone(0, -10, 0.1).crossmatch(whole, "other", 5, how="outer").table(names)
    assert set(alone["other.id"].to_pylist()) == set(whole.read(["id"])["id"].tolist())
    copy = torchhats.write(tmp_path / "copy", whole, size=1000)
    assert sorted_rows(copy.table(["id", "ra"]), "id", "ra") == sorted_rows(whole.table(["id", "ra"]), "id", "ra")


def test_wrong_concat(both, survey, tmp_path):
    one, other, _ = both
    with pytest.raises(ValueError, match="no catalogs"):
        torchhats.concat([])
    with pytest.raises(ValueError, match="rename gives them the same names"):
        torchhats.concat([one, other.rename({"ra": "alpha"})])
    with pytest.raises(TypeError, match="name has the type"):
        torchhats.concat([one, other.rename({"colour": "name"})]).read()
    large = torchhats.write(tmp_path / "large", {"ra": [1.0], "dec": [1.0], "id": [(1 << 60) + 1]})
    floats = torchhats.write(tmp_path / "floats", {"ra": [1.0], "dec": [1.0], "id": [0.5]})
    with pytest.raises(pa.ArrowException):
        torchhats.concat([large, floats]).read()


def test_a_column_of_pixels_that_one_does_not_have(files, table, tmp_path):
    less = torchhats.open(made_catalog(tmp_path, table)).rename({"_healpix_29": "old"})
    whole = torchhats.concat([torchhats.open(files), less])
    batch = whole.read(["_healpix_29", "ra", "dec"])
    assert torch.equal(batch["_healpix_29"], torchhats.pixels(29, batch["ra"], batch["dec"]))


@pytest.fixture
def linked(files, tmp_path):
    """Two catalogs, and one that says which rows belong together."""
    left = torchhats.open(files)
    stars = left.read(["id", "ra", "dec"])
    random = np.random.default_rng(8)
    rows = random.permutation(stars.rows)[:2000]
    right = {
        "key": np.arange(2000) + 5,
        "ra": stars["ra"].numpy()[rows],
        "dec": np.clip(stars["dec"].numpy()[rows] + random.normal(0, 2 / 3600, 2000), -90, 90),
        "mag": random.normal(size=2000),
    }
    right = torchhats.write(tmp_path / "right", right, size=300)
    link = {"id": stars["id"][rows], "key": np.arange(2000) + 5, "ra": stars["ra"][rows], "dec": stars["dec"][rows]}
    link = {name: column[:1500] for name, column in link.items()} | {"_dist_arcsec": random.random(1500)}
    torchhats.write(tmp_path / "link", link, size=400, margin=None)
    place = tmp_path / "link/link/hats.properties"
    text = place.read_text().replace("=object", "=association")
    text += (
        "hats_col_assn_primary=id\nhats_col_assn_primary_assn=id\nhats_col_assn_join=key\nhats_col_assn_join_assn=key\n"
    )
    place.write_text(text)
    wanted = dict(zip(link["id"].tolist(), zip(link["key"].tolist(), link["_dist_arcsec"].tolist())))
    return left, right, place, wanted


@pytest.mark.parametrize("has_places", [True, False])
def test_join_through_an_association(linked, has_places):
    left, right, place, wanted = linked
    if not has_places:
        # Such catalogs can have pixels only.
        place.write_text(
            "\n".join(
                line for line in place.read_text().splitlines() if "_col_ra" not in line and "_col_dec" not in line
            )
        )
    link = torchhats.open(place.parent)
    assert (link._sky.ra is None) != has_places
    batch = left.join(right, "right", through=link).read(["id", "right.key", "right_link._dist_arcsec"])
    assert (
        dict(zip(batch["id"].tolist(), zip(batch["right.key"].tolist(), batch["right_link._dist_arcsec"].tolist())))
        == wanted
    )
    batch = left.join(right, "right", through=link, how="left").read(["id", "right.key"], fill={"right.key": -1})
    assert batch.rows == left.count() and (batch["right.key"] >= 0).sum() == len(wanted)
    # Columns that are there already.
    for pairs in (left.crossmatch(link, "x"), left.rename({"mag": "right.mag"}).crossmatch(right, "right")):
        with pytest.raises(ValueError, match="two columns called (x._dist_arcsec|right.mag)"):
            pairs.read()
    with pytest.raises(ValueError, match="no association"):
        left.join(right, "right", through=right)
    for wrong in ({}, {"on": "id", "through": link}):
        with pytest.raises(ValueError, match="either a column or"):
            left.join(right, "right", **wrong)
    with pytest.raises(ValueError, match="lists"):
        left.join(right, "right", through=link, lists=True)


def test_extension(linked, tmp_path):
    left, right, _, wanted = linked
    more = torchhats.write(
        tmp_path / "more", right.crossmatch(left, "star", 30).batches(300, ["key", "ra", "dec", "mag", "star.id"])
    )
    count = more.count()
    root = tmp_path / "stars"
    torchhats.write(root, left.batches(1000, ["id", "ra", "dec"]), "stars")
    text = "#HATS Extension\nobs_collection=mags\nhats_primary_table_url=stars\nhats_col_assn_primary=id\nhats_col_assn_join=star_id\n"
    (root / "mags.properties").write_text(text + f"hats_assn_join_table_url={tmp_path}/more\n")
    with (root / "collection.properties").open("a") as file:
        file.write("all_extensions=brightness mags.properties\n")
    stars = torchhats.open(root)
    batch = stars.extension("brightness").read(
        ["id", "brightness.mag", "brightness.star_id"], fill={"brightness.star_id": -1}
    )
    has_some = batch["brightness.star_id"] >= 0
    assert has_some.sum() == count and torch.equal(batch["id"][has_some], batch["brightness.star_id"][has_some])
    assert batch["brightness.mag"][~has_some].isnan().all() and set(batch["id"].tolist()) == set(
        left.read(["id"])["id"].tolist()
    )
    assert stars.extension("brightness", how="inner").count() == count
    # By its address, with a place that is relative to it.
    (tmp_path / "other.properties").write_text(text + "hats_assn_join_table_url=more\nhats_ext_join_style=inner\n")
    assert stars.extension(str(tmp_path / "other.properties")).read(["id", "mags.mag"]).rows == count
    with pytest.raises(ValueError, match="The collection has brightness"):
        stars.extension("nothing")
    with pytest.raises(ValueError, match="describes no extension"):
        stars.extension(str(root / "collection.properties"))


@pytest.fixture(params=[8, 29])
def dust(request, tmp_path):
    """A map of half of the sky with pixels of the order 6, and a hole."""
    pixels = np.arange(6 << 12)
    pixels = pixels[(pixels < 100) | (pixels > 163)]
    ra, dec = _sky.degrees_of(_sky.centers(6, pixels))
    torchhats.write(
        tmp_path / "dust", {"ra": ra, "dec": dec, "ebv": pixels / 2, "pixel": pixels}, size=5000, margin=None
    )
    root = tmp_path / "dust/dust"
    for place in (root / "dataset").rglob("*.parquet"):
        rows = pa.parquet.read_table(place).drop_columns(["ra", "dec", "_healpix_29"])
        # Maps have the first small pixel of each large one, here also those of another order.
        first = pa.array(rows["pixel"].to_numpy() << 2 * (request.param - 6))
        pa.parquet.write_table(rows.add_column(0, f"_healpix_{request.param}", first), place)
    (root / "dataset/_common_metadata").unlink()
    text = (
        (root / "hats.properties")
        .read_text()
        .replace("=object", "=map")
        .replace("_healpix_29", f"_healpix_{request.param}")
    )
    text = "\n".join(line for line in text.splitlines() if "_col_ra" not in line and "_col_dec" not in line)
    (root / "hats.properties").write_text(text.replace("healpix_order=29", f"healpix_order={request.param}"))
    return torchhats.open(root)


def test_values_of_a_map(files, dust):
    stars = torchhats.open(files)
    names = ["id", "ra", "dec", "dust.ebv", "dust.pixel"]
    batch = stars.sample(dust, "dust", order=6).read(names, fill={"dust.pixel": -1})
    pixels = torchhats.pixels(6, batch["ra"], batch["dec"])
    is_known = (pixels < 100) | (pixels > 163) & (pixels < 6 << 12)
    assert batch.rows == stars.count() and torch.equal(batch["dust.pixel"], torch.where(is_known, pixels, -1))
    assert torch.equal(batch["dust.ebv"][is_known], pixels[is_known] / 2) and batch["dust.ebv"][~is_known].isnan().all()
    assert stars.sample(dust, "dust", order=6, how="inner").count() == is_known.sum()
    # Without an order, the last pixel before a hole goes on.
    batch = stars.sample(dust, "dust", how="inner").read(["id", "ra", "dec", "dust.pixel"])
    pixels = torchhats.pixels(6, batch["ra"], batch["dec"])
    assert torch.equal(batch["dust.pixel"], torch.where((pixels >= 100) & (pixels < 164), 99, pixels))
    assert "dust._dist_arcsec" not in stars.sample(dust, "dust").schema.names
    with pytest.raises(ValueError, match="left"):
        stars.sample(dust, "dust", how="outer")

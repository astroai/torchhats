import pickle

import numpy as np
import pyarrow as pa
import pytest
import torch

from torchhats import Batch, Ragged, _tensors
from torchhats._tensors import batch_of, joined
from torchhats._write import table_of


def lists(dtype=torch.float64):
    values = {"time": torch.arange(6, dtype=dtype), "band": list("grggrr")}
    return Ragged(values, torch.tensor([0, 2, 2, 6]))


def test_ragged():
    lists = Ragged(torch.arange(1, 7), torch.tensor([0, 2, 2, 6]))
    padded, is_there = lists.padded()
    assert padded.tolist() == [[1, 2, 0, 0], [0, 0, 0, 0], [3, 4, 5, 6]]
    assert is_there.sum(1).tolist() == [2, 0, 4] == lists.lengths.tolist()
    assert lists.padded(1, fill=-1)[0].tolist() == [[1], [-1], [3]]
    assert lists[1:][1].tolist() == [3, 4, 5, 6] == lists[-1].tolist()
    assert [part.tolist() for part in lists.to_nested().unbind()] == [[1, 2], [], [3, 4, 5, 6]]
    for wrong in (3, slice(0, 3, 2)):
        with pytest.raises(IndexError):
            lists[wrong]


def test_some_lists():
    some = lists().take([2, 0, 2, 1])
    assert some.offsets.tolist() == [0, 4, 6, 10, 10]
    assert some.values["time"].tolist() == [2, 3, 4, 5, 0, 1, 2, 3, 4, 5]
    assert "".join(some.values["band"]) == "ggrrgrggrr"
    assert len(some.take([])) == 0
    assert some.take(torch.tensor([False, True, False, True])).offsets.tolist() == [0, 2, 2]
    with pytest.raises(TypeError, match="texts"):
        lists().padded()


def test_a_number_for_each_list():
    values = torch.tensor([1.0, 5.0, float("nan"), 2.0, 4.0, 3.0], dtype=torch.float64, requires_grad=True)
    lists = Ragged(values, torch.tensor([0, 2, 2, 6, 6]))
    nan = float("nan")
    for how, wanted in (
        ("sum", [6, 0, 9, 0]),
        ("mean", [3, nan, 3, nan]),
        ("min", [1, nan, 2, nan]),
        ("max", [5, nan, 4, nan]),
    ):
        assert np.array_equal(lists.reduce(how).detach(), np.array(wanted, float), equal_nan=True)
    lists.reduce("mean")[[0, 2]].sum().backward()
    assert values.grad.tolist() == [0.5, 0.5, 0, 1 / 3, 1 / 3, 1 / 3]
    whole = Ragged(torch.tensor([1, 2, 200], dtype=torch.uint8), torch.tensor([0, 1, 3]))
    assert whole.reduce("sum").tolist() == [1, 202] and whole.reduce("mean").tolist() == [1, 101]
    with pytest.raises(ValueError, match="how is one of"):
        lists.reduce("median")


@pytest.mark.parametrize("rows", [10, 70_000])
def test_batches_together_and_apart(rows):
    """Few rows go another way than many."""
    random = np.random.default_rng(0)
    offsets = np.append(0, np.cumsum(random.integers(0, 4, rows)))
    count = offsets[-1]
    curve = [pa.ListArray.from_arrays(offsets.astype("i4"), pa.array(random.normal(size=count))) for _ in range(2)]
    table = pa.table(
        {
            "id": np.arange(rows),
            "x": pa.array(random.normal(size=rows), mask=random.random(rows) < 0.2),
            "name": [str(i) for i in range(rows)],
            "curve": pa.StructArray.from_arrays(curve, ["a", "b"]),
        }
    )
    whole = batch_of(table).in_library("torch")
    parts = [batch_of(table.slice(start, 3 + rows // 7)) for start in range(0, rows, 3 + rows // 7)]
    # A batch in which nothing is missing knows nothing about that.
    parts[0]._valid.clear()
    parts[0]["x"][:] = 1
    some = torch.from_numpy(random.permutation(rows))
    found = joined(parts).take(some).in_library("torch")
    first = parts[0].rows
    assert torch.equal(found["id"], some) and found["name"] == [str(i) for i in some.tolist()]
    is_first = some < first
    assert found.valid("x")[is_first].all() and torch.equal(
        found.valid("x")[~is_first], whole.valid("x")[some][~is_first]
    )
    wanted = whole["curve"].take(some)
    for name in "ab":
        assert torch.equal(found["curve"].values[name], wanted.values[name])
        i = rows // 2
        assert found["curve"][i][name].tolist() == table["curve"][some[i].item()][name].as_py()
    assert torch.equal(found["curve"].offsets, wanted.offsets)


def small():
    columns = {"a": torch.arange(3), "b": torch.tensor([1.0, 2, 3]).double(), "c": ["x", "y", "z"], "d": lists()}
    return Batch(columns, {"b": torch.tensor([True, False, True])})


def test_other_places():
    batch = small().to("meta")
    assert batch["a"].is_meta and batch["d"].values["time"].is_meta and batch.valid("b").is_meta
    assert batch["c"] == ["x", "y", "z"] and batch["d"].values["band"] == list("grggrr")
    half = small()["d"].to("cpu", torch.float32)
    assert half.values["time"].dtype == torch.float32
    again = pickle.loads(pickle.dumps(small()))
    assert (
        type(again) is Batch
        and torch.equal(again["a"], small()["a"])
        and again.valid("b").tolist() == [True, False, True]
    )
    assert again["d"][2]["time"].tolist() == [2, 3, 4, 5]


def test_valid():
    batch = small()
    assert batch.take(batch.valid("b"))["c"] == ["x", "z"] and batch.take([]).rows == 0
    assert batch.valid("a").all() and batch.rows == 3 and Batch().rows == 0
    with pytest.raises(TypeError, match="no single numbers"):
        batch.valid("c")
    with pytest.raises(KeyError):
        batch.valid("nothing")


def test_numpy():
    batch = small().in_library("numpy")
    assert (
        type(batch["a"]) is np.ndarray and batch.valid("b").tolist() == [True, False, True] and batch.valid("a").all()
    )
    assert type(batch["d"].values["time"]) is np.ndarray and type(batch["d"].offsets) is np.ndarray
    padded, is_there = Ragged(torch.arange(3), torch.tensor([0, 1, 3]), "numpy").padded()
    assert padded.tolist() == [[0, 0], [1, 2]] and type(is_there) is np.ndarray


def test_jax():
    jax = pytest.importorskip("jax")
    batch = small()
    with pytest.raises(TypeError, match="jax_enable_x64"):
        batch.in_library("jax")
    one = Batch({"x": torch.tensor([1.0, 2.0]), "l": Ragged(torch.tensor([1.0, 2, 3]), torch.tensor([0, 1, 3]))})
    made = one.in_library("jax")
    assert isinstance(made["x"], jax.Array) and made["x"].dtype == "float32" and made.valid("x").all()
    assert made["l"].reduce("sum").tolist() == [1, 5] and made["l"].lengths.tolist() == [1, 2]
    with jax.enable_x64(True):
        made = batch.in_library("jax", jax.devices()[0])
        assert made["a"].dtype == "int64" and made["b"].dtype == "float64"


def test_wrong_fills():
    table = pa.table(
        {"a": pa.array([1, None], pa.int8()), "b": pa.array([1.0, None], pa.float16()), "c": pa.array([True, None])}
    )
    batch = batch_of(table, {"a": -1, "c": False})
    assert batch["a"].tolist() == [1, -1] and batch["b"].isnan().tolist() == [False, True]
    assert batch["c"].tolist() == [True, False] and batch.valid("c").tolist() == [True, False]
    for wrong in (300, 1.5):
        with pytest.raises(ValueError):
            batch_of(table, {"a": wrong, "c": False})


@pytest.fixture
def images():
    """Three objects with images in some bands, each a list of rows, which are lists of numbers."""
    random = np.random.default_rng(1)
    return [random.normal(size=(count, 4, 5)) for count in (2, 0, 3)]


def test_lists_of_lists(images):
    kind = pa.struct([("band", pa.list_(pa.string())), ("flux", pa.list_(pa.list_(pa.list_(pa.float64()))))])
    rows = [{"band": list("gri")[: len(one)], "flux": one.tolist()} for one in images]
    table = pa.table({"id": [0, 1, 2], "image": pa.array(rows, kind)})
    batch = batch_of(table).in_library("torch")
    image = batch["image"]
    assert image.values["band"] == list("grgri") and image.lengths.tolist() == [2, 0, 3]
    whole = np.concatenate(images)
    assert np.array_equal(image.values["flux"].stacked(), whole)
    assert image[2]["band"] == list("gri") and np.array_equal(image[2]["flux"].stacked(), images[2])
    assert np.array_equal(image[1:].values["flux"].stacked(), images[2])
    last = image[2:].stacked()
    assert last["band"] == [list("gri")] and np.array_equal(last["flux"][0], images[2])
    assert "Ragged(5 lists, values=Ragged(20 lists" in repr(image)
    some = batch.take([2, 0])["image"]
    assert np.array_equal(some.values["flux"].stacked(), np.concatenate([images[2], images[0]]))
    both = joined([batch, batch.take([1, 0])])["image"]
    assert np.array_equal(both.values["flux"].stacked(), np.concatenate([whole, images[0]]))
    assert np.array_equal(batch.in_library("numpy")["image"].values["flux"].stacked(), whole)
    assert pickle.loads(pickle.dumps(batch))["image"].values["flux"].stacked().shape == (5, 4, 5)
    moved = batch.to(torch.float32)["image"]
    assert moved.values["flux"].stacked().dtype == torch.float32 and moved.values["band"] == list("grgri")
    assert table_of(batch).cast(table.schema) == table
    for work in (image.padded, lambda: image.reduce("sum"), image.to_nested):
        with pytest.raises(TypeError, match="lists"):
            work()
    with pytest.raises(ValueError, match="from 0 to 3 entries"):
        batch["image"].stacked()
    with pytest.raises(TypeError, match="Ask for one of them"):
        Ragged(image, torch.tensor([0, 3])).stacked()
    assert Ragged(image.values["flux"], torch.tensor([0, 5])).stacked().shape == (1, 5, 4, 5)


def test_columns_with_parts_of_several_kinds():
    kind = pa.struct(
        [("bytes", pa.binary()), ("size", pa.float32()), ("count", pa.int64()), ("lines", pa.list_(pa.int16()))]
    )
    rows = [
        {"bytes": b"ab", "size": 1.5, "count": 3, "lines": [1, 2]},
        None,
        {"bytes": b"", "size": None, "count": 5, "lines": None},
        {"bytes": None, "size": 2.5, "count": None, "lines": [7]},
    ]
    table = pa.table({"image": pa.array(rows, kind)})
    batch = batch_of(table, {"image.count": -1})
    assert not batch.is_ready()
    batch = batch.in_library("torch")
    image = batch["image"]
    assert batch.rows == image.rows == 4 and image["bytes"] == [b"ab", None, b"", None]
    assert image["count"].tolist() == [3, -1, 5, -1] and image.valid("count").tolist() == [True, False, True, False]
    assert image["size"].isnan().tolist() == [False, True, True, False]
    assert image["lines"].lengths.tolist() == [2, 0, 0, 1]
    assert batch.part(2, 4)["image"]["lines"].values.tolist() == [7]
    both = joined([batch, batch.take([3])])["image"]
    assert both["count"].tolist() == [3, -1, 5, -1, -1] and both.valid("count").tolist()[-2:] == [False, False]
    assert table_of(batch)["image"].to_pylist()[0] == rows[0]
    with pytest.raises(TypeError, match="no single numbers"):
        batch.valid("image")


def test_vectors_that_are_missing():
    kind = pa.list_(pa.float32(), 3)
    array = pa.array([[1, 2, 3], [9, 9, 9], None, [4, None, 6], None], kind)
    for some in (array, array.slice(1), array.slice(2, 2)):
        batch = batch_of(pa.table({"x": some}))
        wanted = [[np.nan if x is None else x for x in one or [None] * 3] for one in some.to_pylist()]
        assert np.array_equal(batch["x"].numpy(), np.array(wanted, "f4"), equal_nan=True)
        assert torch.equal(batch.valid("x"), ~batch["x"].isnan())
    assert batch_of(pa.table({"x": pa.nulls(2, kind)}))["x"].shape == (2, 3)


def test_curves_that_are_missing():
    kind = pa.struct([("time", pa.list_(pa.float64())), ("mag", pa.list_(pa.float32()))])
    array = pa.array([{"time": [1, 2], "mag": [3, 4]}, None, {"time": [5], "mag": [6]}, None], kind)
    for some in (array, array.slice(1)):
        curve = batch_of(pa.table({"x": some}))["x"]
        assert curve.lengths.tolist() == [len(one["time"]) if one else 0 for one in some.to_pylist()]
        assert curve.values["mag"].tolist() == [mag for one in some.to_pylist() if one for mag in one["mag"]]


def test_lists_of_things_with_parts():
    """As the spaxels and images of MaNGA are."""
    square = pa.list_(pa.list_(pa.float32(), 2), 2)
    entry = pa.struct(
        [("name", pa.string()), ("flux", square), ("at", pa.struct([("x", pa.int64()), ("y", pa.string())]))]
    )
    rows = [
        [{"name": f"{i}{j}", "flux": [[i, j], [0, 1]], "at": {"x": 10 * i + j, "y": "a"}} for j in range(3)]
        for i in range(4)
    ]
    for kind in (pa.list_(entry), pa.large_list(entry), pa.list_(entry, 3)):
        array = pa.array(rows, kind)
        for some, wanted in ((array, rows), (array.slice(1, 2), rows[1:3])):
            batch = batch_of(pa.table({"x": some})).in_library("torch")
            made = batch["x"]
            assert list(made.values) == ["name", "flux", "at.x", "at.y"] and len(made) == len(wanted)
            assert made.values["name"] == [one["name"] for row in wanted for one in row]
            assert made.values["at.x"].tolist() == [one["at"]["x"] for row in wanted for one in row]
            assert made.stacked()["flux"].shape == (len(wanted), 3, 2, 2)
            assert made[1]["flux"].tolist() == [one["flux"] for one in wanted[1]]
            again = joined([batch, batch.take([0])])["x"]
            assert again[len(wanted)]["at.y"] == ["a"] * 3 and len(again) == len(wanted) + 1
            assert table_of(batch)["x"].type.field("flux").type.value_type == square
    texts = batch_of(pa.table({"x": pa.array([["a", "b"], ["c", None]], pa.list_(pa.string(), 2))})).in_library("torch")
    assert texts["x"][1] == ["c", None] and texts["x"].stacked() == [["a", "b"], ["c", None]]
    curves = pa.array(
        [[{"mag": [1, 2]}, {"mag": []}], [], [{"mag": [3]}]], pa.list_(pa.struct([("mag", pa.list_(pa.int32()))]))
    )
    curves = batch_of(pa.table({"x": curves}))["x"]
    assert curves[0]["mag"].lengths.tolist() == [2, 0] and curves[2]["mag"][0].tolist() == [3]


def test_a_missing_list_with_entries():
    """Arrow can have some at the place of a list that is missing, and nobody wants them."""
    mask = pa.array([False, True, False])
    lists = pa.ListArray.from_arrays(pa.array([0, 1, 3, 4], pa.int32()), pa.array([1.0, 2.0, 3.0, 4.0]), mask=mask)
    curves = pa.StructArray.from_arrays([lists, lists], ["x", "y"], mask=mask)
    batch = batch_of(pa.table({"list": lists, "curve": curves}))
    assert batch["list"].values.tolist() == [1, 4] and batch["list"].lengths.tolist() == [1, 0, 1]
    assert batch["curve"].values["y"].tolist() == [1, 4] and batch["curve"].lengths.tolist() == [1, 0, 1]


@pytest.mark.parametrize("way", ["usual", "with threads", "too many entries"])
def test_one_batch_of_several_tables(way, table, monkeypatch):
    if way == "with threads":
        monkeypatch.setattr(_tensors, "_LARGE", 0)
    if way == "too many entries":

        def below(tables):
            raise pa.ArrowInvalid("offset overflow while concatenating arrays")

        monkeypatch.setattr(_tensors, "below", below)
    tables = [table.slice(start, 700) for start in range(0, 6000, 700)]
    made = _tensors.batch_of_all(tables, {"count": -1}).in_library("torch")
    assert table_of(made).equals(table_of(batch_of(table, {"count": -1}).in_library("torch"))) and made.rows == 6000
    for name in ("count", "parallax"):
        assert made.valid(name).tolist() == table[name].is_valid().to_pylist()

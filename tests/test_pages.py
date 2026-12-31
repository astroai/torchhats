import http.server
import threading
import time

import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

import torchhats
from torchhats import _files, _pages, _read
from torchhats._read import File

ROWS = 3000


def many_columns():
    random = np.random.default_rng(0)
    mask = random.random(ROWS) < 0.2
    offsets = np.append(0, np.cumsum(random.integers(0, 12, ROWS))).astype("i4")
    count = offsets[-1]
    times, mags = pa.array(np.sort(random.normal(size=count))), pa.array(random.normal(size=count).astype("f4"))
    marks = pa.array(random.integers(0, 5, count), mask=random.random(count) < 0.1)
    lists = [pa.ListArray.from_arrays(offsets, values) for values in (times, mags, marks)]
    words = np.array(["", "a", "é", "a longer text"])[random.integers(0, 4, ROWS)]
    return pa.table(
        {
            "number": np.sort(random.integers(0, 1 << 60, ROWS)),
            "float": pa.array(random.normal(size=ROWS), mask=mask),
            "short": pa.array(random.integers(-5, 5, ROWS).astype("i2"), mask=mask),
            "is": pa.array(random.random(ROWS) < 0.5, mask=mask),
            "text": pa.array(words, mask=mask),
            "kind": pa.array(words).dictionary_encode(),
            "time": pa.array(random.integers(0, 1 << 50, ROWS), pa.timestamp("us")),
            "fixed": pa.FixedSizeListArray.from_arrays(pa.array(random.normal(size=ROWS * 3)), 3),
            "list": lists[1],
            "curve": pa.StructArray.from_arrays(lists, ["time", "mag", "mark"]),
            "points": pa.ListArray.from_arrays(offsets, pa.StructArray.from_arrays([times, marks], ["x", "y"])),
            "place": pa.StructArray.from_arrays([pa.array(words), pa.array(mask)], ["a", "b"], mask=pa.array(mask)),
            "missing": pa.array(
                [None if no else [i] * (i % 3) for i, no in enumerate(mask)], pa.large_list(pa.int32())
            ),
            "deep": pa.array([[[i], [i, 2]][: i % 3] for i in range(ROWS)]),
            "map": pa.array([[(str(i), i)] for i in range(ROWS)], pa.map_(pa.string(), pa.int64())),
            "nothing": pa.nulls(ROWS, pa.float32()),
        }
    )


WAYS = {
    "usual": {},
    "newer pages": {"data_page_version": "2.0"},
    "zstd": {"compression": "zstd", "use_dictionary": False},
    "not packed": {"compression": "none"},
    "deltas": {
        "use_dictionary": False,
        "column_encoding": {"number": "DELTA_BINARY_PACKED", "text": "DELTA_BYTE_ARRAY"},
    },
    "sums": {"write_page_checksum": True, "compression": "gzip"},
}


@pytest.fixture(scope="module", params=WAYS)
def written(request, tmp_path_factory):
    table = many_columns()
    place = tmp_path_factory.mktemp("pages") / "a.parquet"
    how = {"write_page_index": True, "data_page_size": 500, "write_batch_size": 16, "row_group_size": 1700}
    pq.write_table(table, place, **how, **WAYS[request.param])
    return table, place


def test_pages_are_as_the_whole(written, pages_only, monkeypatch):
    table, place = written
    asked = []
    read = _files.Near.read
    monkeypatch.setattr(_files.Near, "read", lambda self, ranges: asked.append(ranges) or read(self, ranges))
    file = File(fsspec.filesystem("file"), str(place))
    random = np.random.default_rng(1)
    for group, first, count in ((0, 0, 1700), (1, 1700, 1300)):
        for rows in ([0], [count - 1], [5, 6, 7, 900], np.unique(random.integers(0, count, 60)), range(300, 700)):
            rows = np.array(rows)
            wanted = table.take(pa.array(first + rows))
            found = file.read(group, table.column_names, rows)
            found.validate(full=True)
            assert found.num_rows == len(rows)
            for name in table.column_names:
                assert found[name].to_pylist() == wanted[name].to_pylist(), name
            # Some leaves of a column only.
            some = file.read(group, ["curve.mark", "curve.time", "points.list.element.y"], rows)
            some = {name: some[name].to_pylist() for name in some.column_names}
            assert some["curve"] == [{"time": one["time"], "mark": one["mark"]} for one in wanted["curve"].to_pylist()]
            assert some["points"] == [[{"y": one["y"]} for one in some] for some in wanted["points"].to_pylist()]
    # It has read a few pages, and not the columns.
    asked.clear()
    file.read(0, ["number", "curve"], np.array([5, 900]))
    size = sum(stop - start for ranges in asked for start, stop in ranges)
    # All pages of a column need its dictionary, which is most of it here.
    has_dictionary = file.metadata.row_group(0).column(0).has_dictionary_page
    assert asked and size < file.size(0, ["number", "curve"]) / (1.2 if has_dictionary else 5)


def test_rows_by_the_index_of_values(written):
    table, place = written
    file = File(fsspec.filesystem("file"), str(place))
    numbers = table["number"].to_numpy()[:1700]
    pages = file.pages(0, [0])
    longest = np.diff(pages._index(0, [0])[0][2]).max()
    assert longest < 300
    random = np.random.default_rng(2)
    for _ in range(50):
        starts = np.sort(random.integers(0, 1 << 60, random.integers(0, 4)))
        ranges = np.stack([starts, np.append(starts[1:], 1 << 60) // 2 + starts // 2 + 1], -1).reshape(-1, 2)
        rows = pages.rows_between(0, 0, ranges)
        wanted = np.flatnonzero(((numbers[:, None] >= ranges[:, 0]) & (numbers[:, None] < ranges[:, 1])).any(1))
        assert np.isin(wanted, rows).all() and (np.diff(rows) > 0).all()
        # Rows of pages, of which those at the ends have some more.
        assert len(rows) <= len(wanted) + len(ranges) * 2 * longest


def test_a_damaged_index(written):
    """Wrong bytes give an error, or as many rows as were asked for."""
    table, place = written
    data = place.read_bytes()
    file = File(fsspec.filesystem("file"), str(place))
    chunk = file.pages(0, [0])._groups[0][0]
    start, size = chunk[_pages._WHERE_PAGES][1], chunk[_pages._SIZE_PAGES][1]
    rows = np.array([3, 1500])
    wanted = table["number"].take(pa.array(rows)).to_pylist()
    random = np.random.default_rng(3)
    system = fsspec.filesystem("memory")
    errors = 0
    for i in range(150):
        broken = bytearray(data)
        at = start + int(random.integers(0, size))
        broken[at] = int(random.integers(0, 256))
        if i % 3 == 0:
            broken[at : start + size] = bytes(start + size - at)
        system.pipe("/broken.parquet", bytes(broken))
        file = File(system, "/broken.parquet")
        try:
            (found,) = file.pages(0, [0]).read(0, [0], rows)
        except (ValueError, OSError, pa.ArrowException):
            errors += 1
        else:
            assert found.num_rows == 2
            assert (
                bytes(broken[start : start + size]) != data[start : start + size]
                or found["number"].to_pylist() == wanted
            )
    assert errors > 75


class Server(http.server.BaseHTTPRequestHandler):
    """Sends files, and knows ranges if `has_ranges`. `says` has an answer for the first request of each file."""

    protocol_version = "HTTP/1.1"
    files, says, missing, has_ranges, asked = {}, None, 404, True, []

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if self.says and self.path not in [path for _, path, *_ in self.asked]:
            self.asked.append((self.command, self.path, 0, 0))
            self.send_error(self.says)
            return
        if self.path not in self.files:
            self.send_error(self.missing)
            return
        data = self.files[self.path]
        start, stop, code = 0, len(data), 200
        wanted = self.headers.get("Range")
        if wanted and self.has_ranges:
            first, last = wanted.removeprefix("bytes=").split("-")
            start, stop = (int(first), int(last or len(data) - 1) + 1) if first else (max(stop - int(last), 0), stop)
            stop, code = min(stop, len(data)), 206
        self.asked.append((self.command, self.path, start, stop))
        self.send_response(code)
        self.send_header("Content-Length", str(stop - start))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{len(data)}")
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(data[start:stop])

    def log_message(self, *args):
        pass


@pytest.fixture
def server(tmp_path):
    kind = type("Mine", (Server,), {"asked": []})
    made = http.server.ThreadingHTTPServer(("127.0.0.1", 0), kind)
    threading.Thread(target=made.serve_forever, daemon=True).start()
    kind.address = f"http://127.0.0.1:{made.server_port}"
    yield kind
    made.shutdown()
    made.server_close()


@pytest.fixture(scope="module")
def large(tmp_path_factory):
    random = np.random.default_rng(4)
    count = 200_000
    table = pa.table({"id": np.arange(count), "x": random.normal(size=count), "y": random.normal(size=(count))})
    place = tmp_path_factory.mktemp("large") / "a.parquet"
    pq.write_table(table, place, write_page_index=True, data_page_size=20_000, compression="none", use_dictionary=False)
    return table, place


@pytest.mark.parametrize("has_ranges", [True, False])
def test_servers(server, large, has_ranges, monkeypatch):
    pytest.importorskip("aiohttp")
    monkeypatch.setattr(_files, "_END", 1 << 14)
    table, place = large
    server.files, server.has_ranges = {"/a.parquet": place.read_bytes()}, has_ranges
    catalog = torchhats.open(f"{server.address}/a.parquet")
    assert not server.asked
    if not has_ranges:
        # Each request would send the whole file again, so it comes once.
        found = catalog.read(["id", "x"])
        assert np.array_equal(found["x"], table["x"]) and len([one for one in server.asked if one[0] == "GET"]) == 1
        return
    found = catalog.read(["id", "x"])
    assert np.array_equal(found["id"], table["id"]) and np.array_equal(found["x"], table["x"])
    server.asked.clear()
    found = catalog.read(["id", "x"], where=pc.field("id").isin([7, 100_000]))
    assert found["id"].tolist() == [7, 100_000] and found["x"].tolist() == table["x"].take([7, 100_000]).to_pylist()
    # The end, the ids, and the pages of two rows. The second column does not come as a whole.
    assert sum(stop - start for *_, start, stop in server.asked) < 1_600_000 + 400_000


def test_a_server_that_stops(server, large, monkeypatch):
    """A file that is shorter than its footer says is an error."""
    pytest.importorskip("aiohttp")
    table, place = large
    data = place.read_bytes()
    server.files = {"/a.parquet": data[:1000] + data[-20_000:]}
    monkeypatch.setattr(_files, "_END", 1 << 14)
    monkeypatch.setattr("time.sleep", lambda _: None)
    with pytest.raises((OSError, ValueError, pa.ArrowException)):
        torchhats.open(f"{server.address}/a.parquet").read(["id", "x"])


@pytest.mark.parametrize("says", [None, 503, 429, 500, 403])
def test_a_catalog_on_a_server_that_has_bad_moments(server, files, table, says, monkeypatch):
    """What it says once is asked again. What it always says about files that are not there is not."""
    pytest.importorskip("aiohttp")
    monkeypatch.setattr("time.sleep", lambda _: None)
    server.files = {
        f"/{place.relative_to(files).as_posix()}": place.read_bytes() for place in files.rglob("*") if place.is_file()
    }
    if says == 403:
        # Servers that do not let one list files say this of those that are not there.
        server.missing = 403
    else:
        server.says = says
    some = torchhats.open(server.address).cone(0, -10, 0.05).read(["id"])
    assert sorted(some["id"].tolist()) == sorted(torchhats.open(files).cone(0, -10, 0.05).read(["id"])["id"].tolist())
    with pytest.raises(FileNotFoundError if says != 403 else Exception, match="hats.properties|403"):
        torchhats.open(f"{server.address}/other")


def test_requests_that_fail_at_first(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    tries = []

    def ask():
        tries.append(1)
        if len(tries) < 3:
            raise OSError("the network is away")
        return b"a"

    assert _files.again(ask) == b"a" and len(tries) == 3
    with pytest.raises(FileNotFoundError):
        _files.again(lambda: open("/there/is/nothing"))


def test_files_that_are_none(tmp_path):
    system = fsspec.filesystem("memory")
    for data in (b"", b"PAR1", b"a text that is no table", b"PAR1" + b"\xff" * 4 + b"PAR1"):
        (tmp_path / "a.parquet").write_bytes(data)
        system.pipe("/a.parquet", data)
        for place in (tmp_path / "a.parquet", "memory://a.parquet"):
            with pytest.raises((OSError, ValueError)):
                torchhats.open(place).read()


def test_the_same_from_memory(paged, table, pages_only):
    """Missing values are filled in the memory of a table, which must not change the file."""
    system = fsspec.filesystem("memory")
    system.put(str(paged), "/paged", recursive=True)
    here, there = torchhats.open(paged), torchhats.open("memory://paged")
    for _ in range(2):
        for catalog in (here, there):
            batch = catalog.cone(0, -10, 0.05).read(["id", "count", "mag"], fill={"count": -1})
            assert ((batch["count"] == -1) == ~batch.valid("count")).all() and not batch.valid("count").all()
            assert batch.rows > 300
    one, other = (c.cone(0, -10, 0.05).table() for c in (here, there))
    assert one.equals(other)


def images(count):
    kind = pa.struct([("name", pa.string()), ("flux", pa.list_(pa.list_(pa.float32())))])
    made = np.random.default_rng(0).normal(size=(count, 6, 50)).astype("f4").tolist()
    return pa.array([None if i % 9 == 4 else {"name": str(i), "flux": one} for i, one in enumerate(made)], kind)


@pytest.mark.parametrize("is_near", [True, False])
def test_large_columns_in_pieces(server, tmp_path, is_near, monkeypatch):
    """Images of a few rows, where the file has all of its images in one group of rows and no index of its pages."""
    count = 1000
    table = pa.table({"id": np.arange(count), "image": images(count), "x": np.arange(count) / 7})
    place = tmp_path / "a.parquet"
    pq.write_table(table, place, compression="none", use_dictionary=False, data_page_size=5000, write_batch_size=8)
    for name, value in (("_LARGE", 100_000), ("_PIECE", 30_000), ("_BUFFER", 1000)):
        monkeypatch.setattr(_read, name, value)
    monkeypatch.setattr(_files, "_WINDOW", 50_000)
    monkeypatch.setattr(_files, "_END", 1 << 10)
    server.files = {"/a.parquet": place.read_bytes()}
    catalog = torchhats.open(place if is_near else f"{server.address}/a.parquet")
    for rows in (range(count), [0], [count - 1], [3, 4, 5, 700], range(200, 900)):
        server.asked.clear()
        assert catalog.table(where=pc.field("id").isin(list(rows))).equals(table.take(pa.array(list(rows))))
        if not is_near:
            asked = sum(stop - start for *_, start, stop in server.asked)
            # Nothing comes from behind the last row. Before it, nobody knows where the rows are.
            assert asked < 1.1 * place.stat().st_size * max(rows[-1] / count, 0.2)
    assert catalog.table().equals(table)
    assert catalog.read(["image.name"])["image"]["name"][3:6] == ["3", None, "5"]


def test_pages_of_a_file_with_thousands_of_columns(tmp_path):
    table = pa.table(
        {f"x{i}": np.arange(3000) + i for i in range(1500)} | {"image": images(3000), "y.z": np.arange(3000)}
    )
    place = tmp_path / "a.parquet"
    pq.write_table(table, place, write_page_index=True, use_dictionary=False)
    file = File(fsspec.filesystem("file"), str(place))
    begin = time.perf_counter()
    found = file.read(0, table.column_names, np.array([5, 2000]))
    assert found.select(table.column_names).equals(table.take(pa.array([5, 2000]))) and time.perf_counter() - begin < 5

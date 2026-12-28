"""Catalogs in files of Parquet, and in particular those of HATS, which cut the sky into pixels."""

import csv
import io
import itertools
import queue
import threading
from collections import deque

import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from torch.utils.data import IterableDataset, get_worker_info

from . import _sky
from ._tensors import Batch, batch_of

PIXEL = "_healpix_29"


def open(path, *, storage_options=None):
    """A catalog of HATS, or files of Parquet.

    `path` is a folder with a collection or a catalog, on a disk or an address such as `https://…` or `s3://…`. For other
    catalogs it is a file, a pattern such as `rows/*.parquet`, or a list of files. `storage_options` go to fsspec.
    """
    options = storage_options or {}
    if isinstance(path, (list, tuple)):
        found = [fsspec.core.url_to_fs(str(one), **options) for one in path]
        if not found:
            raise ValueError("there are no files")
        return Catalog(found[0][0], [Part(place) for _, place in found])
    files, root = fsspec.core.url_to_fs(str(path), **options)
    if "*" in root:
        places = sorted(files.glob(root))
        if not places:
            raise FileNotFoundError(f"no file is like {path}")
        return Catalog(files, [Part(place) for place in places])
    root = root.rstrip("/")
    if root.endswith((".parquet", ".pq", ".parq")) and not files.isdir(root):
        return Catalog(files, [Part(root)])
    collection = _properties(files, f"{root}/collection.properties")
    if collection:
        root = f"{root}/{collection['hats_primary_table_url'].strip('/')}"
    properties = _properties(files, f"{root}/hats.properties") or _properties(files, f"{root}/properties")
    if properties is None:
        raise FileNotFoundError(f"{path} is no catalog of HATS: it has no hats.properties")
    return _hats(files, root, (collection or {}) | properties)


def _properties(files, place):
    try:
        text = files.cat_file(place).decode()
    except FileNotFoundError:
        return None
    pairs = [line.split("=", 1) for line in text.splitlines() if "=" in line and not line.startswith("#")]
    return {name.strip(): value.strip().replace("\\:", ":").replace("\\=", "=") for name, value in pairs}


def _hats(files, root, properties):
    text = files.cat_file(f"{root}/partition_info.csv").decode()
    suffix = properties.get("hats_npix_suffix", ".parquet")
    parts = []
    for row in csv.DictReader(io.StringIO(text), skipinitialspace=True):
        order, pixel = int(row["Norder"]), int(row["Npix"])
        place = f"{root}/dataset/Norder={order}/Dir={pixel // 10000 * 10000}/Npix={pixel}"
        if suffix != "/":
            place += suffix
        parts.append(Part(place, order, pixel, is_folder=suffix == "/"))
    return Catalog(files, parts, properties)


class Part:
    """The rows of one pixel of the sky, or of any file."""

    __slots__ = ("is_folder", "order", "pixel", "place")

    def __init__(self, place, order=None, pixel=None, is_folder=False):
        self.place = place
        self.order = order
        self.pixel = pixel
        self.is_folder = is_folder

    def __repr__(self):
        return f"Part({self.place!r})" if self.order is None else f"Part(order={self.order}, pixel={self.pixel})"


class Cone:
    """A circle on the sky."""

    def __init__(self, ra, dec, radius):
        self.center = _sky.vectors(ra, dec)
        self.radius = float(np.radians(radius))

    def ranges(self, part):
        return _sky.around(part.order, part.pixel, self.center, self.radius)

    def has(self, ra, dec):
        return _sky.distances(_sky.vectors(ra, dec), self.center) <= self.radius


class Catalog:
    """The rows of a catalog. Nothing is read before somebody asks for them.

    `parts` are its pieces, which for HATS are pixels of the sky. `properties` has what HATS says about the catalog.
    """

    def __init__(self, files, parts, properties=None, cone=None):
        self._files = files
        self.parts = parts
        self.properties = properties or {}
        self._cone = cone

    def __repr__(self):
        name = self.properties.get("obs_collection", self.parts[0].place if self.parts else "")
        return f"<torchhats.Catalog {name}: {len(self.parts)} parts>"

    @property
    def schema(self):
        """The columns and their types, as Arrow has them."""
        with _Reader(self, self.parts[0]) as reader:
            return reader.schema

    def __getitem__(self, i):
        """The same catalog with some of its parts only."""
        parts = self.parts[i]
        return Catalog(self._files, parts if isinstance(parts, list) else [parts], self.properties, self._cone)

    def cone(self, ra, dec, radius):
        """The rows within a circle on the sky, all in degrees. Files that cannot have any are not opened."""
        if self._cone is not None:
            raise ValueError("this is a circle of a catalog already")
        if "hats_col_ra" not in self.properties:
            raise ValueError("only a catalog of HATS says where its rows are on the sky")
        if not 0 <= radius <= 180:
            raise ValueError("the radius is between 0 and 180 degrees")
        cone = Cone(ra, dec, radius)
        parts = [part for part in self.parts if len(cone.ranges(part))]
        return Catalog(self._files, parts, self.properties, cone)

    def read(self, columns=None, *, where=None, fill=None):
        """All rows as one `Batch`, for what fits in memory. The arguments are those of `batches`."""
        tables = []
        for part in self.parts:
            with _Reader(self, part) as reader:
                tables += [reader.read([group], columns, where) for group in reader.groups()]
        if not tables:
            if not self.parts:
                raise ValueError("no part of the catalog is there")
            with _Reader(self, self.parts[0]) as reader:
                tables = [reader.read([], columns, None)]
        return batch_of(pa.concat_tables(tables), fill)

    def batches(self, size, columns=None, *, shuffle=False, seed=0, mix=8, where=None, fill=None, drop_last=False,
                share=(0, 1), ahead=2):  # fmt: skip
        """Go through all rows in batches of `size`. See `Batches`."""
        return Batches(self, size, columns, shuffle, seed, mix, where, fill, drop_last, share, ahead)


class _Reader:
    """An open part: a file, or several that count as one."""

    def __init__(self, catalog, part):
        files = catalog._files
        self._catalog, self._part = catalog, part
        places = [part.place]
        if part.is_folder:
            places = sorted(place for place in files.ls(part.place, detail=False) if place.endswith(".parquet"))
        self._opened = []
        self._files = []
        is_local = isinstance(files, fsspec.implementations.local.LocalFileSystem)
        try:
            for place in places:
                # The file system of Arrow reads local files without a detour through Python.
                source = place if is_local else files.open(place, "rb", cache_type="none", block_size=1 << 20)
                if not is_local:
                    self._opened.append(source)
                # Close columns come with one request.
                self._files.append(pq.ParquetFile(source, pre_buffer=not is_local, memory_map=False))
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        for file in (*self._files, *self._opened):
            file.close()

    @property
    def schema(self):
        return self._files[0].schema_arrow

    def groups(self):
        """The groups of rows that can have what is wanted: the number of a file, and that of a group in it."""
        found = [(i, j) for i, file in enumerate(self._files) for j in range(file.num_row_groups)]
        cone = self._catalog._cone
        if cone is None:
            return found
        ranges = cone.ranges(self._part)
        return [group for group in found if self._can_have(group, ranges)]

    def _can_have(self, group, ranges):
        about = self._files[group[0]].metadata.row_group(group[1])
        for i in range(about.num_columns):
            column = about.column(i)
            if column.path_in_schema == PIXEL:
                known = column.statistics
                if known is None or not known.has_min_max:
                    return True
                return bool(((ranges[:, 0] <= known.max) & (ranges[:, 1] > known.min)).any())
        return True

    def read(self, groups, columns, where):
        """Rows as a table of Arrow, with only the columns that somebody wants."""
        names = list(columns) if columns is not None else None
        cone, extra = self._catalog._cone, []
        if names is not None:
            self._check(names)
            if where is not None:
                extra += _names_in(where, self.schema.names)
        if cone is not None:
            properties = self._catalog.properties
            ra, dec = properties["hats_col_ra"], properties["hats_col_dec"]
            extra += [ra, dec]
        if not groups:
            table = self.schema.empty_table()
            table = table if names is None else self._files[0].read_row_groups([], columns=names)
            return _in_order(table, names)
        wanted = None if names is None else list(dict.fromkeys(names + extra))
        table = pa.concat_tables([self._files[i].read_row_group(j, columns=wanted) for i, j in groups])
        if cone is not None:
            table = table.filter(pa.array(cone.has(table[ra].to_numpy(), table[dec].to_numpy())))
        if where is not None:
            table = table.filter(where)
        return _in_order(table, names)

    def _check(self, names):
        for name in names:
            kind = self.schema
            for step in name.split("."):
                index = kind.get_field_index(step) if name not in self.schema.names else 0
                if index < 0:
                    raise KeyError(f"there is no column {name}, but {', '.join(self.schema.names)}")
                kind = kind.field(index).type if name not in self.schema.names else kind


def _names_in(where, names):
    # Arrow has no function for this. A name too much only costs time.
    text = str(where)
    return [name for name in names if name in text]


def _in_order(table, names):
    """Only what was asked for. Arrow has the columns in the order of the file."""
    if names is None:
        return table
    return table.select(
        list(dict.fromkeys(name if name in table.column_names else name.split(".")[0] for name in names))
    )


class Batches(IterableDataset):
    """Batches of a catalog, for a loop or for a `DataLoader` with `batch_size=None`.

    size: rows of a batch. The last one can have fewer, unless `drop_last`.
    columns: their names, also of parts such as "lightcurve.g_flux". Without them, all are read.
    shuffle: the rows come in a random order, which `seed` and the epoch decide. The parts come in a random order, `mix`
        groups of rows are in memory together, and their rows are shuffled.
    where: an expression of `pyarrow.compute` that says which rows to take.
    fill: numbers for missing values, by the names of columns. Floats are NaN there without it.
    share: `(rank, count)` gives each of several processes parts of its own. The workers of a `DataLoader` share them
        without that. They do not all get the same number of batches.
    ahead: so many groups of batches are read before they are needed.
    """

    def __init__(self, catalog, size, columns, shuffle, seed, mix, where, fill, drop_last, share, ahead):
        if size < 1 or mix < 1:
            raise ValueError("size and mix are at least 1")
        rank, count = share
        if not 0 <= rank < count:
            raise ValueError("share is the number of a process, from 0 on, and how many there are")
        self.catalog = catalog
        self.size = size
        self.columns = columns
        self.shuffle = shuffle
        self.seed = seed
        self.mix = mix if shuffle else 1
        self.where = where
        self.fill = fill
        self.drop_last = drop_last
        self.share = (rank, count)
        self.ahead = ahead
        self.epoch = 0

    def set_epoch(self, epoch):
        """The next loop has another order. Without this, each loop has that of the epoch after the last one."""
        self.epoch = epoch

    def __iter__(self):
        epoch, self.epoch = self.epoch, self.epoch + 1
        rank, count = self.share
        worker = get_worker_info()
        if worker is not None:
            rank, count = rank * worker.num_workers + worker.id, count * worker.num_workers
        return _soon(self._batches(epoch, rank, count), self.ahead)

    def _batches(self, epoch, rank, count):
        random = np.random.default_rng([self.seed, epoch])
        parts = list(self.catalog.parts)
        if self.shuffle:
            # All processes shuffle in the same way, so that each part is in one of them.
            random.shuffle(parts)
        random = np.random.default_rng([self.seed, epoch, rank])
        left = None
        groups = self._groups(parts[rank::count], random)
        while some := list(itertools.islice(groups, self.mix)):
            table = pa.concat_tables(some if left is None else [left, *some])
            rows = table.num_rows
            if self.shuffle:
                table = table.take(pa.array(random.permutation(rows)))
            end = rows - rows % self.size
            for start in range(0, end, self.size):
                yield batch_of(table.slice(start, self.size), self.fill)
            # What is left goes to the next ones. It is copied, so that it does not hold all of them in memory.
            left = table.take(pa.array(np.arange(end, rows)))
        if left is not None and left.num_rows and not self.drop_last:
            yield batch_of(left, self.fill)

    def _groups(self, parts, random):
        """Tables with the rows of a group, from several parts in turns if the rows are to be mixed."""
        parts = deque(parts)
        opened = []
        try:
            while parts or opened:
                while parts and len(opened) < self.mix:
                    reader = _Reader(self.catalog, parts.popleft())
                    groups = reader.groups()
                    if self.shuffle:
                        random.shuffle(groups)
                    opened.append((reader, deque(groups)))
                for one in list(opened):
                    reader, groups = one
                    if groups:
                        yield reader.read([groups.popleft()], self.columns, self.where)
                    if not groups:
                        opened.remove(one)
                        reader.close()
        finally:
            for reader, _ in opened:
                reader.close()


def _soon(work, count):
    """What a generator makes, while a thread of its own is a few steps ahead."""
    if count < 1:
        yield from work
        return
    made = queue.Queue(count)
    is_over = threading.Event()

    def put(item):
        while not is_over.is_set():
            try:
                return made.put(item, timeout=0.1)
            except queue.Full:
                continue

    def run():
        try:
            for item in work:
                put((item, None))
                if is_over.is_set():
                    break
            put((None, None))
        except BaseException as error:
            put((None, error))
        finally:
            work.close()

    thread = threading.Thread(target=run, daemon=True, name="torchhats")
    thread.start()
    try:
        while True:
            item, error = made.get()
            if error is not None:
                raise error
            if item is None:
                return
            yield item
    finally:
        is_over.set()
        thread.join()


__all__ = ["Batch", "Batches", "Catalog", "open"]

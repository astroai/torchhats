"""Catalogs in files of Parquet, and in particular those of HATS, which cut the sky into pixels."""

import copy
import csv
import io
import itertools
import os
import queue
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import PureWindowsPath

import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset, get_worker_info

from . import _sky
from ._files import again, texts
from ._read import File, Part, Reader, Sky, below, shape
from ._tensors import batch_of, batch_of_all, joined

_FOLDERS = {"Norder", "Dir", "Npix"}
# What an association catalog says: the column of the first catalog, that of its own with the same values, that with the
# values of the second one, and the column there.
_JOINED = ("hats_col_assn_primary", "hats_col_assn_primary_assn", "hats_col_assn_join_assn", "hats_col_assn_join")
# So many bytes of rows are read ahead at most, but always one group.
_MEMORY = 1 << 30


def open(path, library="torch", device=None, *, storage_options=None):
    """A catalog of HATS, or files of Parquet.

    path: a folder with a collection or a catalog, on a disk or an address such as `https://…` or `s3://…`. For other
        catalogs it is a file, a pattern such as `rows/*.parquet`, or a list of files.
    library: "torch", "jax" or "numpy", for the arrays that one gets.
    device: where they are, such as "cuda". It is a device of the library.
    storage_options: these go to fsspec.
    """
    if library not in ("torch", "jax", "numpy"):
        raise ValueError(f"{library} is not torch, jax or numpy")
    if library == "numpy" and device is not None:
        raise ValueError("NumPy has no devices")
    how = {"library": library, "device": device}
    options = storage_options or {}
    if isinstance(path, (list, tuple)):
        found = [fsspec.core.url_to_fs(str(one), **options) for one in path]
        if not found:
            raise ValueError("there are no files")
        return Catalog(found[0][0], [Part(place) for _, place in found], **how)
    files, root = fsspec.core.url_to_fs(str(path), **options)
    if "*" in root:
        places = sorted(files.glob(root))
        if not places:
            raise FileNotFoundError(f"no file is like {path}")
        return Catalog(files, [Part(place) for place in places], **how)
    root = root.rstrip("/")
    if root.endswith((".parquet", ".pq", ".parq")):
        return Catalog(files, [Part(root)], **how)
    return _opened(files, root, how)


def _opened(files, root, how):
    """A collection or a catalog in a folder."""
    (text,) = texts(files, [f"{root}/collection.properties"])
    collection = _pairs_in(text) if text else None
    main = f"{root}/{collection['hats_primary_table_url'].strip('/')}" if collection else root
    made = _hats(files, main, collection or {}, how)
    if made is None:
        raise FileNotFoundError(f"{root} is no catalog of HATS: it has no hats.properties")
    made._collection = root if collection else None
    return made


def _pairs_in(text):
    text = text.decode()
    pairs = [line.split("=", 1) for line in text.splitlines() if "=" in line and not line.startswith("#")]
    return {name.strip(): value.strip().replace("\\:", ":").replace("\\=", "=") for name, value in pairs}


def _hats(files, root, collection, how):
    places = [f"{root}/{name}" for name in ("hats.properties", "properties", "partition_info.csv")]
    new, old, rows = texts(files, places)
    if new is None and old is None:
        return None
    if rows is None:
        raise FileNotFoundError(f"{places[2]} is not there, so nobody knows the parts of the catalog")
    properties = collection | _pairs_in(old if new is None else new)
    suffix = properties.get("hats_npix_suffix", ".parquet")
    parts = []
    for order, pixel in _cells_in(rows, places[2]):
        place = f"{root}/dataset/Norder={order}/Dir={pixel // 10000 * 10000}/Npix={pixel}"
        if suffix != "/":
            place += suffix
        parts.append(Part(place, order, pixel, suffix == "/", properties.get("dataproduct_type") == "margin"))
    made = Catalog(files, parts, properties, **how)
    made._root = root
    return made


def _cells_in(rows, place):
    """The order and the pixel of each part that a list has."""
    try:
        rows = csv.DictReader(io.StringIO(rows.decode()), skipinitialspace=True)
        cells = [(int(row["Norder"]), int(row["Npix"])) for row in rows]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{place} is damaged: it has no Norder and Npix for each part") from error
    if any(not (0 <= order <= _sky.FINEST and 0 <= pixel < 12 << 2 * order) for order, pixel in cells):
        raise ValueError(f"{place} is damaged: it has pixels that are not there")
    starts, stops = (
        np.array([pixel + i << 2 * (_sky.FINEST - order) for order, pixel in cells], np.int64) for i in (0, 1)
    )
    along = np.argsort(starts)
    if (starts[along][1:] < stops[along][:-1]).any():
        raise ValueError(f"{place} is damaged: two parts have the same place on the sky, so rows would come twice")
    return cells


class Catalog:
    """The rows of a catalog. Nothing is read before somebody asks for them.

    `parts` are its pieces, which for HATS are pixels of the sky. `properties` has what HATS says about the catalog.
    `cone`, `box`, `polygon`, `moc`, `pixels`, `where` and `find` give the same catalog with some of its rows only, and
    can follow each other.
    """

    def __init__(self, files, parts, properties=None, library="torch", device=None):
        self._files = files
        self.parts = parts
        self.properties = properties or {}
        self._sky = Sky(self.properties)
        self._library, self._device = library, device
        self._root = self._collection = None
        self._regions, self._where = (), None
        self._is_whole = True
        # It says what the columns are, also after a search that leaves no parts.
        self._example = parts[0] if parts else None
        self._types = []
        self._sizes = self._margin = None

    def _with(self, **changes):
        made = copy.copy(self)
        made.__dict__.update(changes)
        made._is_whole, made._sizes = False, None
        return made

    def _called(self):
        return self.properties.get("obs_collection", self.parts[0].place if self.parts else "")

    def __repr__(self):
        return f"<torchhats.{type(self).__name__} {self._called()}: {len(self.parts)} parts>"

    def _reader(self, part):
        return Reader(self._files, part, self._sky, self._regions, self._where)

    @property
    def schema(self):
        """The columns and their types, as Arrow has them."""
        if not self._types:
            self._types.append(self._common_schema() or self._schema_of_a_part())
        return self._types[0]

    def _common_schema(self):
        """What a small file of the catalog says, because some servers can only send whole files with rows."""
        if self._root is None:
            return None
        try:
            (text,) = texts(self._files, [f"{self._root}/dataset/_common_metadata"])
            made = pq.read_schema(pa.BufferReader(text)) if text else None
        except (OSError, pa.ArrowException):
            return None
        # Where the names of folders are columns there, it is not known whether the files have them too.
        return None if made is None or not _FOLDERS.isdisjoint(made.names) else made

    def _schema_of_a_part(self):
        if self._example is None:
            raise ValueError("the catalog has no parts at all, so nobody knows its columns")
        return self._reader(self._example).schema

    def __getitem__(self, i):
        """The same catalog with some of its parts only."""
        parts = self.parts[i]
        return self._only(parts if isinstance(parts, list) else [parts])

    def _only(self, parts):
        return self._with(parts=parts)

    def _within(self, ranges):
        """The rows within ranges of pixels, for one who knows which parts can have some."""
        return self._with(_regions=(*self._regions, _sky.Ranges(ranges)))

    def rename(self, names):
        """The same rows with other names for some columns, a dict from old to new names."""
        from ._together import renamed

        return renamed(self, names)

    # Some of the rows

    def search(self, region):
        """The rows within a region of the sky. Files that cannot have any are not opened."""
        if not self._sky.has_places or any(part.order is None for part in self.parts):
            raise ValueError("only a catalog of HATS says where its rows are on the sky")
        cells = [part.cells() for part in self.parts]
        counts = [len(some) for some in cells]
        orders = np.repeat(np.array([part.order for part in self.parts], np.int64), counts)
        is_touched = region.touches(orders, np.concatenate([np.empty(0, np.int64), *cells]))
        numbers = np.repeat(np.arange(len(cells)), counts)
        parts = [self.parts[i] for i in np.unique(numbers[is_touched])]
        return self._with(parts=parts, _regions=(*self._regions, region))

    def cone(self, ra, dec, radius):
        """The rows within a circle on the sky, all in degrees."""
        return self.search(_sky.Cone(ra, dec, radius))

    def box(self, ra=None, dec=None):
        """The rows between two right ascensions and two declinations, in degrees. `ra=(350, 10)` goes over 0."""
        return self.search(_sky.Box(ra, dec))

    def polygon(self, corners):
        """The rows within a polygon, a list of (ra, dec) in degrees. Its edges are parts of great circles, and it can have
        dents."""
        return self.search(_sky.Polygon(corners))

    def moc(self, moc):
        """The rows within a coverage map: a `mocpy.MOC`, or an array (n, 2) with ranges of pixels of the order 29."""
        ranges = getattr(moc, "to_depth29_ranges", moc)
        return self.search(_sky.Ranges(ranges() if callable(ranges) else ranges))

    def pixels(self, order, pixels):
        """The rows within some pixels of HEALPix, in the nested order. `torchhats.pixels` has their numbers."""
        pixels = _sky.distinct(np.asarray(pixels, np.int64))
        if len(pixels) and not (0 <= pixels[0] and pixels[-1] < 12 << 2 * order):
            raise ValueError(f"the order {order} has pixels from 0 to {(12 << 2 * order) - 1}")
        return self.search(_sky.Ranges(_sky.ranges_of(order, pixels)))

    def where(self, expression):
        """The rows for which an expression is true, such as `pyarrow.compute.field("ruwe") < 1.4`."""
        return self._with(_where=expression if self._where is None else self._where & expression)

    def find(self, column, values):
        """The rows that have one of some values in a column for which the collection has an index, such as numbers of
        sources. Only files with such rows are opened."""
        names = self.properties.get("all_indexes", "").split()
        indexes = dict(zip(names[::2], names[1::2]))
        if column not in indexes or self._collection is None:
            known = f"There are some for {', '.join(indexes)}. " if indexes else ""
            raise ValueError(
                f"the catalog has no index of {column}. {known}Without one, "
                f"where(pyarrow.compute.field({column!r}).isin(…)) looks at all rows"
            )
        wanted = pc.field(column).isin(pa.array(np.asarray(values).ravel().tolist()))
        root = f"{self._collection}/{indexes[column]}/dataset"
        about = pq.read_metadata(pa.BufferReader(again(lambda: self._files.cat_file(f"{root}/_metadata"))))
        groups = File.groups_of(about, about.schema.to_arrow_schema(), wanted)
        places = dict.fromkeys(about.row_group(group).column(0).file_path for group in groups)
        index = Catalog(self._files, [Part(f"{root}/{place}") for place in places]).where(wanted)
        has_places = self._sky.pixel in about.schema.names
        found = index.table([self._sky.pixel] if has_places else ["Norder", "Npix"]) if places else None
        if found is None or not found.num_rows:
            ranges = np.empty((0, 2), np.int64)
        elif has_places:
            pixels = _sky.distinct(found[0].to_numpy())
            ranges = self._sky.fine(np.stack([pixels, pixels + 1], -1))
        else:
            ranges = np.concatenate(
                [
                    _sky.ranges_of(int(order), [pixel])
                    for order, pixel in {tuple(row.values()) for row in found.to_pylist()}
                ]
            )
        return self.search(_sky.Ranges(ranges)).where(wanted)

    @property
    def margin(self):
        """The rows just outside of each part, as a catalog with the same parts, or None. A collection can have it."""
        name = self.properties.get("default_margin") or next(iter(self.properties.get("all_margins", "").split()), None)
        if self._margin is None and name and self._collection is not None:
            how = {"library": self._library, "device": self._device}
            self._margin = _hats(self._files, f"{self._collection}/{name}", {}, how)
        if self._margin is None:
            return None
        return self._margin._with(_regions=self._regions, _where=self._where)

    # With another catalog

    def crossmatch(self, other, name, arcsec=1.0, *, neighbours=1, beyond=0.0, how="inner", lists=False):
        """Pairs of rows that are close to each other on the sky, as a catalog. See `Pairs`.

        other: a catalog of HATS.
        name: its columns get this and a dot before their names, such as "ztf.mag". "ztf._dist_arcsec" is how far the
            two places are from each other.
        arcsec: how far that can be.
        neighbours: so many rows of the other catalog does each row get, the nearest ones. None is for all.
        beyond: rows that are not farther than this are left out, for example the same star in the same catalog.
        how: "inner" leaves out rows without a neighbour. "left" keeps them, and the other columns lack values there.
            "outer" also keeps the rows of the other catalog that are in no pair, after all others. The columns "_ra" and
            "_dec" are then the places of all rows, those of this catalog where there is one.
        lists: each row comes once, and has all of its neighbours in a `Ragged` for each column.
        """
        from ._pairs import Near, paired

        return paired(self, other, name, Near(arcsec, neighbours, beyond), how, lists)

    def join(self, other, name, on=None, *, through=None, how="inner", lists=False, arcsec=10.0):
        """Pairs of rows that have the same value in a column, such as the number of a source. See `crossmatch`.

        on: the name of the column, or a pair of names if they differ.
        through: an association catalog, which says which rows of the two catalogs belong together, instead of `on`. Its
            own columns get the name with "_link." before them.
        arcsec: the places in the two catalogs do not differ by more than this.
        """
        from ._pairs import Same, linked, paired

        if (on is None) == (through is None):
            raise ValueError("a join needs either a column or an association catalog")
        if through is not None:
            return linked(self, other, name, through, how, lists, arcsec)
        left, right = (on, on) if isinstance(on, str) else on
        return paired(self, other, name, Same(left, right, arcsec), how, lists)

    def sample(self, sky_map, name, *, order=None, how="left"):
        """The rows with the values of a map of the sky at their places, such as the dust in front of them.

        sky_map: a catalog of HATS whose rows are pixels. A row counts for all places from its pixel on to that of the
            next row in the same part.
        order: rows of the map are pixels of this order, and count for nothing beyond. It matters if the map has holes.
        how: "left" keeps rows for which the map has nothing, and "inner" does not.
        """
        from ._pairs import Under, paired

        if how == "outer":
            raise ValueError('how is "left" or "inner"')
        return paired(self, sky_map, name, Under(order), how, False)

    def extension(self, name, *, how=None):
        """The rows with the columns of an extension, which has more about them in a catalog of its own. They get the
        name and a dot before their names.

        name: one of those that the collection says it has, or the address of a file `*.properties`.
        how: "left" keeps rows that the extension does not have, and "inner" does not. The extension says it otherwise.
        """
        names = self.properties.get("all_extensions", "").split()
        known = dict(zip(names[::2], names[1::2]))
        if name in known and self._collection is not None:
            files, place = self._files, f"{self._collection}/{known[name]}"
        elif str(name).endswith(".properties"):
            files, place = fsspec.core.url_to_fs(str(name))
        else:
            raise ValueError(f"there is no extension {name}. The collection has {', '.join(known) or 'none'}")
        (text,) = texts(files, [place])
        about = _pairs_in(text) if text else {}
        missing = [key for key in ("hats_assn_join_table_url", *_JOINED[::3]) if key not in about]
        if missing:
            raise ValueError(f"{place} describes no extension: it has no {missing[0]}")
        other = about["hats_assn_join_table_url"]
        how_to_open = {"library": self._library, "device": self._device}
        # Windows has places such as C:\catalogs, which do not begin with a slash.
        if "://" in other or other.startswith("/") or PureWindowsPath(other).is_absolute():
            other = open(other, **how_to_open)
        else:
            other = _opened(files, f"{place.rpartition('/')[0]}/{other.strip('/')}", how_to_open)
        called = name if name in known else about.get("obs_collection", "extension")
        how = how or about.get("hats_ext_join_style", "left")
        return self.join(other, called, (about[_JOINED[0]], about[_JOINED[3]]), how=how)

    # The rows

    def table(self, columns=None, *, where=None):
        """All rows as a table of Arrow, for pandas, polars and others."""
        catalog = self if where is None else self.where(where)
        tables = list(_stream(catalog, [(part, None) for part in catalog.parts], columns, lambda table: table))
        return below(tables) if tables else shape(catalog.schema, columns).empty_table()

    def _pixels(self):
        """The pixels of the finest order in which the rows are."""
        return self._sky.pixels(self.table(self._sky.finest(self.schema.names) or self._sky.columns()))

    def read(self, columns=None, *, where=None, fill=None):
        """All rows as one `Batch`, for what fits in memory. The arguments are those of `batches`."""
        catalog = self if where is None else self.where(where)
        plan = [(part, None) for part in catalog.parts]
        tables = list(_stream(catalog, plan, columns, lambda table: table))
        return catalog._finished(batch_of_all(tables or [shape(catalog.schema, columns).empty_table()], fill))

    def _finished(self, batch):
        if self._library == "torch" and self._device is None and batch.is_ready():
            return batch
        if self._library == "torch" and self._device is not None and torch.device(self._device).type == "cuda":
            batch = batch.pin_memory()
        return batch.in_library(self._library, self._device)

    def batches(self, size, columns=None, *, shuffle=False, seed=0, mix=8, where=None, fill=None, drop_last=False,
                share=(0, 1), even=False, steps=None, ahead=2):  # fmt: skip
        """Go through all rows in batches of `size`. See `Batches`."""
        catalog = self if where is None else self.where(where)
        return Batches(catalog, size, columns, shuffle, seed, mix, fill, drop_last, share, even, steps, ahead)

    def count(self):
        """How many rows there are. A whole catalog of HATS says it. Otherwise all files are opened, and if only some rows
        are wanted, the columns are read that say which."""
        if self._is_whole and "hats_nrows" in self.properties:
            return int(self.properties["hats_nrows"])
        return sum(rows for units in self._counted() for _, rows in units)

    def _counted(self):
        """The groups of rows of each part, with the number of their rows that are wanted."""
        if self._sizes is None:

            def counted(part):
                reader = self._reader(part)
                return [(unit, reader.count(unit, reader.find(unit))) for unit in reader.units()]

            with _pool(self._files) as pool:
                self._sizes = list(
                    _ahead(((partial(counted, part), 0) for part in self.parts), pool, 2 * _threads(self._files))
                )
        return self._sizes

    def statistics(self, columns=None):
        """The least and largest value of columns, and how many values are missing, from the ends of the files. It is for
        all rows of the parts, whatever `where` and regions say, and has only numbers that the files know."""

        def known(part):
            made = {}
            for file in Reader(self._files, part, self._sky).files:
                names = file.schema.names if columns is None else columns
                for leaf in file.leaves(names):
                    for group in file.groups(None):
                        chunk = file.metadata.row_group(group).column(leaf)
                        _add(
                            made, chunk.path_in_schema.removesuffix(".list.element"), chunk.statistics, chunk.num_values
                        )
            return made

        found = {}
        with _pool(self._files) as pool:
            for made in _ahead(((partial(known, part), 0) for part in self.parts), pool, 2 * _threads(self._files)):
                for name, one in made.items():
                    found[name] = both(found[name], one) if name in found else one
        return found


def _add(made, name, known, count):
    """What a group of rows says about a column, together with the groups before it."""
    has_both = known is not None and known.has_min_max
    one = {
        "min": known.min if has_both else None,
        "max": known.max if has_both else None,
        "missing": known.null_count if known is not None and known.has_null_count else None,
        "values": count,
    }
    made[name] = both(made[name], one) if name in made else one


def both(one, other):
    """What two groups of rows say about a column."""
    made = {}
    for name, choose in (("min", min), ("max", max), ("missing", sum), ("values", sum)):
        values = [part[name] for part in (one, other)]
        # Without a least and largest number of a group, nobody knows that of all, but for groups without any numbers.
        if name in ("min", "max"):
            values = [part[name] for part in (one, other) if part["missing"] != part["values"]]
        made[name] = None if None in values or not values else choose(values)
    return made


def _threads(files):
    is_near = isinstance(files, fsspec.implementations.local.LocalFileSystem)
    return min(4, os.cpu_count() or 1) if is_near else 8


def _pool(files):
    return ThreadPoolExecutor(_threads(files), "torchhats")


def _ahead(jobs, pool, most, memory=0):
    """What jobs return, in their order, while the next ones are at work. A job is a function and the bytes it needs."""
    jobs = iter(jobs)
    waiting, held, job = deque(), 0, next(jobs, None)
    try:
        while waiting or job is not None:
            while job is not None and len(waiting) < most and (not waiting or held + job[1] <= memory):
                waiting.append((pool.submit(job[0]), job[1]))
                held += job[1]
                job = next(jobs, None)
            made, size = waiting.popleft()
            yield made.result()
            del made
            held -= size
    finally:
        for made, _ in waiting:
            made.cancel()


def _stream(catalog, plan, columns, change, mix=1, random=None):
    """The rows of each group of a plan, after a `change` in the thread that has read them.

    plan: parts, and for each one its groups with their first and last row, or None for all. `mix` parts take turns.
    random: this decides the order of the groups of a part that has None.
    """
    threads = _threads(catalog._files)

    def opened(part, units):
        reader = catalog._reader(part)
        return reader, [(unit, None, None) for unit in reader.units()] if units is None else units

    def read(reader, unit, start, stop):
        table = reader.take(unit, reader.find(unit), columns)
        return change(table if start is None else table.slice(start, stop - start))

    def jobs(readers):
        turns = deque()
        while True:
            while len(turns) < mix and (one := next(readers, None)) is not None:
                reader, units = one
                if random is not None:
                    random.shuffle(units)
                turns.append((reader, deque(units)))
            if not turns:
                return
            for _ in range(len(turns)):
                reader, units = turns.popleft()
                if units:
                    unit, start, stop = units.popleft()
                    yield partial(read, reader, unit, start, stop), reader.size(unit, columns)
                if units:
                    turns.append((reader, units))

    with _pool(catalog._files) as pool:
        readers = _ahead(((partial(opened, *one), 0) for one in plan), pool, max(threads, mix))
        yield from _ahead(jobs(readers), pool, threads, _MEMORY)


class Batches(IterableDataset):
    """Batches of a catalog, for a loop or for a `DataLoader` with `batch_size=None`.

    size: rows of a batch. The last one can have fewer, unless `drop_last`.
    columns: their names, also of parts such as "lightcurve.g_flux". Without them, all are read.
    shuffle: the rows come in a random order, which `seed` and the epoch decide. The parts come in a random order, `mix`
        groups of rows are in memory together, and their rows are shuffled.
    where: an expression of `pyarrow.compute` that says which rows to take.
    fill: numbers for missing values, by the names of columns. Floats are NaN there without it.
    share: `(rank, count)` gives each of several processes parts of its own. The workers of a `DataLoader` share them
        without that. They do not all get the same number of batches, unless `even` or `steps` is there.
    even: all processes of `share` get the same number of rows, and so of batches. Up to `count - 1` rows are left out,
        others in each epoch if they are shuffled. For that, all files are opened at first, and with `where` or a region,
        the columns are read that these need.
    steps: each process gets so many batches, whatever the catalog has. After its last row it starts again, in another
        order if they are shuffled, and an epoch ends early if there are too many rows.
    ahead: so many batches are ready before they are needed.
    """

    def __init__(self, catalog, size, columns, shuffle, seed, mix, fill, drop_last, share, even, steps, ahead):
        if size < 1 or mix < 1:
            raise ValueError("size and mix are at least 1")
        if steps is not None and steps < 1:
            raise ValueError("there is at least one step")
        rank, count = share
        if not 0 <= rank < count:
            raise ValueError("share is the number of a process, from 0 on, and how many there are")
        self.catalog = catalog
        self.size = size
        self.columns = columns
        self.shuffle = shuffle
        self.seed = seed
        self.mix = mix if shuffle else 1
        self.fill = fill
        self.drop_last = drop_last
        self.share = (rank, count)
        self.even = even
        self.steps = steps
        self.ahead = ahead
        self.epoch = 0
        if even:
            # Now, so that the workers of a `DataLoader` get it with the rest.
            catalog._counted()

    def set_epoch(self, epoch):
        """The next loop has another order. Without this, each loop has that of the epoch after the last one."""
        self.epoch = epoch

    def __iter__(self):
        epoch, self.epoch = self.epoch, self.epoch + 1
        worker = get_worker_info()
        workers = (0, 1) if worker is None else (worker.id, worker.num_workers)
        return _soon(self._batches(epoch, *workers), self.ahead)

    def _batches(self, epoch, worker, workers):
        made = self._turn(epoch, 0, worker, workers)
        if self.steps is not None:
            steps = self.steps // workers + (worker < self.steps % workers)
            made = itertools.islice(self._turns(epoch, worker, workers), steps)
        for batch in made:
            if workers > 1 or get_worker_info() is not None:
                # A process sends the whole memory of a tensor to another one, so it should have no more than the batch.
                batch = batch.take(torch.arange(batch.rows))
            yield self.catalog._finished(batch)

    def _turns(self, epoch, worker, workers):
        for turn in itertools.count():
            is_empty = True
            for batch in self._turn(epoch, turn, worker, workers):
                is_empty = False
                yield batch
            if is_empty:
                raise ValueError("there are no rows for this process. With even=True, all have some")

    def _turn(self, epoch, turn, worker, workers):
        """All rows of a process once."""
        random = np.random.default_rng([self.seed, epoch, turn])
        rank, count = self.share
        # All processes shuffle in the same way, so that each part is in one of them.
        plan = (
            self._even(random, worker, workers)
            if self.even
            else self._parts(random, rank * workers + worker, count * workers)
        )
        random = np.random.default_rng([self.seed, epoch, turn, rank, worker])
        rows = _stream(
            *(self.catalog, plan, self.columns, partial(batch_of, fill=self.fill), self.mix),
            random if self.shuffle and not self.even else None,
        )
        return self._shuffled(rows, random) if self.shuffle else self._in_order(rows)

    def _parts(self, random, rank, count):
        parts = list(self.catalog.parts)
        if self.shuffle:
            random.shuffle(parts)
        return [(part, None) for part in parts[rank::count]]

    def _even(self, random, worker, workers):
        """A part of all rows that has the same size for each process."""
        found = [(part, list(units)) for part, units in zip(self.catalog.parts, self.catalog._counted())]
        if self.shuffle:
            random.shuffle(found)
            for _, units in found:
                random.shuffle(units)
        rank, count = self.share
        mine = sum(rows for _, units in found for _, rows in units) // count
        first, last = (rank * mine + mine * (worker + i) // workers for i in (0, 1))
        plan, at = [], 0
        for part, units in found:
            some = []
            for unit, rows in units:
                start, stop = max(first - at, 0), min(last - at, rows)
                if start < stop:
                    some.append((unit, start, stop))
                at += rows
            if some:
                plan.append((part, some))
        return plan

    def _shuffled(self, rows, random):
        left = []
        while some := list(itertools.islice(rows, self.mix)):
            whole = joined(left + some)
            del some
            whole = whole.take(torch.from_numpy(random.permutation(whole.rows)))
            end = whole.rows - whole.rows % self.size
            for start in range(0, end, self.size):
                yield whole.part(start, start + self.size)
            # A copy, so that it does not hold all of them in memory.
            left = [whole.take(torch.arange(end, whole.rows))]
        if left and left[0].rows and not self.drop_last:
            yield left[0]

    def _in_order(self, rows):
        left = None
        for some in rows:
            start = 0
            if left is not None:
                start = min(self.size - left.rows, some.rows)
                left = joined([left, some.part(0, start)])
                if left.rows < self.size:
                    continue
                yield left
                left = None
            end = some.rows - (some.rows - start) % self.size
            for at in range(start, end, self.size):
                yield some.part(at, at + self.size)
            if end < some.rows:
                left = some.take(torch.arange(end, some.rows))
        if left is not None and not self.drop_last:
            yield left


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

"""Writes catalogs in HATS."""

import datetime
import io
import itertools
import tempfile
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from . import _catalog, _sky
from ._read import PIXEL
from ._tensors import Batch, Ragged

# Rows wait in memory until they have so many bytes, and then in files.
_MEMORY = 1 << 31
# No part is smaller than a pixel of this order.
_LAST_ORDER = 10
_GROUP = 1 << 16


def write(path, rows, name=None, *, ra=None, dec=None, size=1_000_000, margin=10.0, index=(), properties=None,
          storage_options=None):  # fmt: skip
    """Write a catalog of HATS, and open it.

    path: a folder that is not there yet, or empty.
    rows: columns as a `Batch`, a dict or a table of Arrow, or a loop over those, or a catalog, which can also be pairs
        of two. Columns are tensors, arrays, lists of `str`, or `Ragged`. Rows that do not fit in memory wait in the
        folder for temporary files.
    name: what the catalog is called. Without it, the name of the folder.
    ra, dec: the columns with the places in degrees. Without them, those of a catalog, or "ra" and "dec".
    size: so many rows does a file have at most, but none is for less than a pixel of the order 10.
    margin: rows that are so many arcseconds outside of a file get into the margin of it, which lsdb needs to match over
        the edges of files. None is for no margin.
    index: names of columns for which `Catalog.find` should work. An index is made in memory.
    properties: more of what `hats.properties` says, such as `{"obs_title": "…"}`.
    storage_options: these go to fsspec.

    A dot in the name of a column becomes "_", because it stands for a part of a column in HATS.
    """
    files, root = fsspec.core.url_to_fs(str(path), **(storage_options or {}))
    root = root.rstrip("/")
    if files.exists(root) and (not files.isdir(root) or files.ls(root, detail=False)):
        raise FileExistsError(f"{path} is there already")
    if size < 1:
        raise ValueError("a file has at least one row")
    name = name or Path(root).name
    columns = isinstance(rows, _catalog.Catalog) and rows._sky
    ra = ra or (columns.ra if columns else None) or "ra"
    dec = dec or (columns.dec if columns else None) or "dec"
    index = [index] if isinstance(index, str) else list(index)
    more = {
        "hats_builder": "torchhats",
        "hats_creation_date": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%MUTC"),
        "hats_version": "v1.0",
        **(properties or {}),
    }
    with tempfile.TemporaryDirectory(prefix="torchhats") as waiting:
        pieces = list(_pieces(_tables(rows), ra, dec, Path(waiting)))
        if not pieces:
            raise ValueError("there are no rows")
        parts = _parts(pieces, size)
        out = _Out(files, root, {"ra": ra, "dec": dec}, more)
        collection = {"obs_collection": name, "hats_primary_table_url": name}
        about = {"dataproduct_type": "object"}
        out.catalog(name, about, [(part, _sky.ranges_of(part[0], [part[1]])) for part in parts], pieces)
        if margin:
            edges = [(part, _edge(*part, np.radians(margin / 3600))) for part in parts]
            about = {
                "dataproduct_type": "margin",
                "hats_primary_table_url": name,
                "hats_margin_threshold": float(margin),
            }
            beside = f"{name}_{margin:g}arcs"
            if out.catalog(beside, about, edges, pieces):
                collection |= {"all_margins": beside, "default_margin": beside}
        for column in index:
            out.index(f"{name}_{column}", name, column, parts, pieces)
        if index:
            collection |= {"all_indexes": " ".join(f"{column} {name}_{column}" for column in index)}
        out.properties("collection.properties", "HATS Collection", collection | more)
    return _catalog.open(path, storage_options=storage_options)


def _tables(rows):
    """The rows as tables of Arrow."""
    if isinstance(rows, _catalog.Catalog):
        yield from _catalog._stream(rows, [(part, None) for part in rows.parts], None, lambda table: table)
    elif isinstance(rows, (pa.Table, pa.RecordBatch)):
        yield pa.table(rows)
    elif isinstance(rows, Mapping):
        yield table_of(rows)
    else:
        for some in rows:
            yield from _tables(some)


def table_of(columns):
    """Columns of tensors, arrays and lists as a table of Arrow."""
    valid = columns._valid if isinstance(columns, Batch) else {}
    made = {}
    for name, column in columns.items():
        if isinstance(column, Ragged):
            made[name] = _lists(column)
        elif isinstance(column, (pa.Array, pa.ChunkedArray, list)):
            made[name] = column
        else:
            made[name] = _array(column, valid.get(name))
    return pa.table(made)


def _numpy(column):
    return column.detach().cpu().numpy() if isinstance(column, torch.Tensor) else np.asarray(column)


def _array(column, valid=None):
    column = _numpy(column)
    mask = None if valid is None else ~_numpy(valid)
    if column.ndim < 2:
        return pa.array(np.atleast_1d(column), mask=mask)
    inner = pa.array(column.reshape(-1), mask=None if mask is None else mask.reshape(-1))
    for length in column.shape[:0:-1]:
        inner = pa.FixedSizeListArray.from_arrays(inner, length)
    return inner


def _lists(column):
    offsets = _numpy(column._offsets)
    made = pa.ListArray if offsets[-1] < 1 << 31 else pa.LargeListArray
    offsets = pa.array(offsets, pa.int32() if made is pa.ListArray else pa.int64())

    def lists(values):
        return made.from_arrays(offsets, pa.array(values) if isinstance(values, list) else _array(values))

    if not column._has_names():
        return lists(column._values)
    return pa.StructArray.from_arrays([lists(values) for values in column._values.values()], list(column._values))


class _Piece:
    """Some of the rows in the order of the sky, in memory or in a file."""

    def __init__(self, tables, ra, dec, place):
        table = pa.concat_tables(tables, promote_options="permissive")
        places = [table[name].combine_chunks().cast(pa.float64()) for name in (ra, dec)]
        if any(one.null_count for one in places):
            raise ValueError(f"{ra} or {dec} lacks some values, so these rows have no place on the sky")
        places = [one.to_numpy() for one in places]
        _sky._check(*places)
        pixels = _sky.pixels(_sky.FINEST, *places).numpy()
        order = np.argsort(pixels, kind="stable")
        self.pixels = pixels[order]
        table = table.select([name for name in table.column_names if name != PIXEL])
        table = table.take(pa.array(order)).add_column(0, PIXEL, pa.array(self.pixels)).combine_chunks()
        self.schema = table.schema
        self._table, self._place = table, place
        if place is not None:
            pq.write_table(table, place, row_group_size=_GROUP, compression="lz4")
            self._table = None

    def rows(self, ranges):
        """The rows whose pixels are in sorted ranges."""
        starts, stops = (np.searchsorted(self.pixels, ranges[:, i]) for i in (0, 1))
        some = starts < stops
        starts, stops = starts[some], stops[some]
        if not len(starts):
            return self.schema.empty_table()
        if self._table is not None:
            return pa.concat_tables([self._table.slice(a, b - a) for a, b in zip(starts, stops)])
        touched = np.unique(
            np.concatenate([np.arange(a // _GROUP, (b - 1) // _GROUP + 1) for a, b in zip(starts, stops)])
        )
        table = pq.ParquetFile(self._place).read_row_groups(touched.tolist())
        # Where the rows of the groups that were read begin among all rows.
        at = np.searchsorted(touched, starts // _GROUP) * _GROUP + starts % _GROUP
        return pa.concat_tables([table.slice(a, b) for a, b in zip(at, stops - starts)])


def _pieces(tables, ra, dec, folder):
    waiting, held, count = [], 0, itertools.count()
    for table in tables:
        # In HATS, a dot in a name stands for a part of a column.
        table = table.rename_columns([name.replace(".", "_") for name in table.column_names])
        if not table.num_rows:
            continue
        waiting.append(table)
        held += table.nbytes
        if held > _MEMORY:
            yield _Piece(waiting, ra, dec, folder / f"{next(count)}.parquet")
            waiting, held = [], 0
    if waiting:
        yield _Piece(waiting, ra, dec, None)


def _parts(pieces, size):
    """The largest pixels that do not have more than so many rows, in the order of the sky."""
    shift = 2 * (_sky.FINEST - _LAST_ORDER)
    found = [np.unique(piece.pixels >> shift, return_counts=True) for piece in pieces]
    pixels, places = np.unique(np.concatenate([one for one, _ in found]), return_inverse=True)
    counts = np.bincount(places, np.concatenate([one for _, one in found])).astype(np.int64)
    parts = []
    for order in range(_LAST_ORDER + 1):
        larger, places = np.unique(pixels >> 2 * (_LAST_ORDER - order), return_inverse=True)
        rows = np.bincount(places, counts)
        is_done = rows <= size if order < _LAST_ORDER else np.ones(len(rows), bool)
        parts += [(order, int(pixel)) for pixel in larger[is_done]]
        pixels, counts = pixels[~is_done[places]], counts[~is_done[places]]
        if not len(pixels):
            break
    return sorted(parts, key=lambda part: part[1] << 2 * (_sky.FINEST - part[0]))


def _edge(order, pixel, radius):
    """Ranges with all places outside of a pixel that are not farther from it than some radians."""
    fine = max(min(_sky.order_for(radius), _sky.FINEST), 0)
    if fine <= order:
        around = _sky.with_neighbours(fine, [pixel >> 2 * (order - fine)])
        return _sky.without(_sky.ranges_of(fine, around), _sky.ranges_of(order, [pixel]))
    # The pixels along the four edges, and all that touch them.
    side = np.arange(1 << (fine - order))
    x = np.concatenate([side, side, side * 0, side * 0 + side[-1]])
    y = np.concatenate([side * 0, side * 0 + side[-1], side, side])
    edge = (pixel << 2 * (fine - order)) + _sky._with_gaps(x) + (_sky._with_gaps(y) << 1)
    return _sky.without(_sky.ranges_of(fine, _sky.with_neighbours(fine, edge)), _sky.ranges_of(order, [pixel]))


class _Out:
    """The folder with a collection."""

    def __init__(self, files, root, places, more):
        self._files, self._root, self._places, self._more = files, root, places, more

    def _open(self, place):
        place = f"{self._root}/{place}"
        self._files.makedirs(place.rsplit("/", 1)[0], exist_ok=True)
        return self._files.open(place, "wb")

    def _table(self, folder, place, table):
        """Write a file, and return what `_metadata` says about it."""
        floats = [path for path, kind in _leaves(table.schema) if pa.types.is_floating(kind)]
        deltas = [path for path, _ in _leaves(table.schema) if path == PIXEL]
        found = []
        with self._open(f"{folder}/dataset/{place}") as file:
            pq.write_table(
                *(table, file),
                row_group_size=_GROUP,
                compression="zstd",
                use_dictionary=[path for path, _ in _leaves(table.schema) if path not in (*floats, *deltas)],
                column_encoding=dict.fromkeys(floats, "BYTE_STREAM_SPLIT")
                | dict.fromkeys(deltas, "DELTA_BINARY_PACKED"),
                # Small pages, so that a reader can get few rows.
                data_page_size=1 << 17,
                write_page_index=True,
                metadata_collector=found,
            )
        found[0].set_file_path(place)
        return found[0]

    def _end(self, folder, schema, found):
        for name, some in (("_metadata", found), ("_common_metadata", None)):
            made = io.BytesIO()
            pq.write_metadata(schema, made, metadata_collector=some)
            with self._open(f"{folder}/dataset/{name}") as file:
                file.write(made.getvalue())

    def properties(self, place, title, pairs):
        text = "".join(f"{name}={value}\n" for name, value in pairs.items())
        with self._open(place) as file:
            file.write(f"#{title}\n{text}".encode())

    def catalog(self, folder, about, parts, pieces):
        """Write the rows of some ranges for each part. Returns whether there were any."""

        def written(part, ranges):
            tables = [piece.rows(ranges) for piece in pieces]
            table = pa.concat_tables(
                [one for one in tables if one.num_rows] or tables[:1], promote_options="permissive"
            )
            if not table.num_rows:
                return None
            if len(pieces) > 1:
                table = table.take(pa.array(np.argsort(table[PIXEL].to_numpy(), kind="stable")))
            order, pixel = part
            place = f"Norder={order}/Dir={pixel // 10000 * 10000}/Npix={pixel}.parquet"
            return part, self._table(folder, place, table.cast(schema))

        schema = pa.unify_schemas([piece.schema for piece in pieces], promote_options="permissive")
        with ThreadPoolExecutor(4) as pool:
            jobs = ((partial(written, *part), 0) for part in parts)
            found = [one for one in _catalog._ahead(jobs, pool, 4) if one is not None]
        if not found:
            return False
        self._end(folder, schema, [metadata for _, metadata in found])
        with self._open(f"{folder}/partition_info.csv") as file:
            file.write(("Norder,Npix\n" + "".join(f"{order},{pixel}\n" for (order, pixel), _ in found)).encode())
        rows = [metadata.num_rows for _, metadata in found]
        pairs = {
            "obs_collection": folder,
            **about,
            "hats_nrows": sum(rows),
            "hats_col_ra": self._places["ra"],
            "hats_col_dec": self._places["dec"],
            "hats_col_healpix": PIXEL,
            "hats_col_healpix_order": _sky.FINEST,
            "hats_npix_suffix": ".parquet",
            "hats_max_rows": max(rows),
            "hats_order": max(order for (order, _), _ in found),
            "moc_sky_fraction": f"{sum(0.25**order for (order, _), _ in found) / 12:.5g}",
        }
        # The last file, so that a catalog that is not complete is none.
        self.properties(f"{folder}/hats.properties", "HATS catalog", pairs | self._more)
        return True

    def index(self, folder, name, column, parts, pieces):
        """Write in which part each value of a column is."""
        everything = _sky.ranges_of(0, np.arange(12))
        tables = [piece.rows(everything).select([PIXEL, column]) for piece in pieces]
        table = pa.concat_tables(tables, promote_options="permissive")
        starts = np.array([pixel << 2 * (_sky.FINEST - order) for order, pixel in parts])
        at = np.searchsorted(starts, table[PIXEL].to_numpy(), "right") - 1
        for i, field in enumerate(("Norder", "Npix")):
            table = table.append_column(field, pa.array(np.array([part[i] for part in parts])[at]))
        table = table.sort_by(column)
        found = []
        for i, start in enumerate(range(0, table.num_rows, 1 << 22)):
            found.append(self._table(folder, f"index/part.{i}.parquet", table.slice(start, 1 << 22)))
        self._end(folder, table.schema, found)
        pairs = {
            "obs_collection": folder,
            "dataproduct_type": "index",
            "hats_nrows": table.num_rows,
            "hats_primary_table_url": name,
            "hats_index_column": column,
        }
        self.properties(f"{folder}/hats.properties", "HATS catalog", pairs | self._more)


def _leaves(schema):
    """The columns of numbers and texts as Parquet calls them, with their types."""

    def of(path, kind):
        if pa.types.is_struct(kind):
            for field in kind:
                yield from of(f"{path}.{field.name}", field.type)
        elif pa.types.is_list(kind) or pa.types.is_large_list(kind) or pa.types.is_fixed_size_list(kind):
            yield from of(f"{path}.list.element", kind.value_type)
        else:
            yield path, kind

    for field in schema:
        yield from of(field.name, field.type)

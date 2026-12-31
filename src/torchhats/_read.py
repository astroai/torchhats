"""Rows of one part of a catalog, with only the columns, groups of rows and pages that somebody needs."""

import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from pyarrow import acero

from . import _sky
from ._files import Far, Near, Pieces, Windows, again
from ._pages import Pages, joined_tables, joins

PIXEL = "_healpix_29"
# Columns with more bytes than this are unpacked in pieces, of about so many bytes, and are not read before that.
_LARGE, _PIECE, _BUFFER = 1 << 28, 1 << 26, 1 << 20
_WIDTHS = {"INT32": 4, "INT64": 8, "FLOAT": 4, "DOUBLE": 8}
# To start threads takes longer than to read so many bytes, or to look at so many rows.
_SMALL, _FEW = 1 << 20, 1 << 14
_ROW = "__row"


class File:
    """An open file of Parquet."""

    def __init__(self, files, place):
        self.is_near = isinstance(files, fsspec.implementations.local.LocalFileSystem)
        self._source = Near(place) if self.is_near else Far(files, place)
        # From a server, pyarrow gets the end of the file only, and later the columns.
        source = self._source.file if self.is_near else pa.BufferReader(self._source.end())
        about = pq.ParquetFile(source, pre_buffer=False)
        self.metadata, self.schema = about.metadata, about.schema_arrow
        self._leaves = None
        self._pages = None
        # Opened files that no thread uses now, because several can read at once.
        self._free = [about] if self.is_near else []

    def leaves(self, names):
        """The numbers of the columns of numbers that belong to some names."""
        if self._leaves is None:
            schema, found = self.metadata.schema, {}
            for i in range(self.metadata.num_columns):
                steps = schema.column(i).path.split(".")
                for n in range(1, len(steps) + 1):
                    found.setdefault(".".join(steps[:n]), []).append(i)
            self._leaves = found
        return sorted({i for name in names for i in self._leaves.get(name, ())})

    def size(self, group, names, unpacked=False):
        """How many bytes some columns of a group have in the file, or about so many in memory."""
        about = self.metadata.row_group(group)
        return sum((_unpacked if unpacked else _packed)(about.column(i)) for i in self.leaves(names))

    def is_small(self, group, names):
        """Whether columns are read as a whole faster than one finds the right pages."""
        return self.size(group, names) <= self._source.small

    def pages(self, group, leaves):
        """What knows the pages of some columns, or None if the file does not say where they are."""
        about = self.metadata.row_group(group)
        if not leaves or not all(about.column(i).has_offset_index for i in leaves):
            return None
        if self._pages is None:
            self._pages = Pages(self.metadata, self._source.footer(), self._source)
        return self._pages

    def read(self, group, names, rows=None):
        """Some columns of a group, and of those all rows or the sorted `rows`."""
        if not names or rows is not None and not len(rows):
            return shape(self.schema, names).empty_table()
        about = self.metadata.row_group(group)
        if rows is None or 2 * len(rows) > about.num_rows or self.is_small(group, names):
            return self._whole(group, names, rows)
        columns, known = {}, dict.fromkeys(self.schema.names)
        for name in names:
            columns.setdefault(split(name, known)[0], []).append(name)
        # Small columns are not worth the search for their pages, and some catalogs have thousands of them.
        small = self._source.small >> 5
        large = [top for top, some in columns.items() if self.size(group, some) > small]
        large = [name for top in large if joins(self.schema.field(top).type) for name in columns[top]]
        leaves = self.leaves(large)
        if (pages := self.pages(group, leaves)) is None:
            return self._whole(group, names, rows)
        pieces = self.size(group, names, unpacked=True) * len(rows) // about.num_rows // _LARGE + 1
        if pieces > 1 < len(rows):
            some = np.array_split(rows, min(pieces, len(rows)))
            return pa.concat_tables([self.read(group, names, one) for one in some])
        tables = pages.read(group, leaves, rows)
        if rest := [name for name in names if name not in set(large)]:
            tables.append(self._whole(group, rest, rows))
        return joined_tables(tables)

    def _whole(self, group, names, rows):
        about = self.metadata.row_group(group)
        extents = [_extent(about.column(i)) for i in self.leaves(names)]
        size = self.size(group, names, unpacked=True)
        is_large = size > _LARGE
        if is_large:
            file = self._opened(self._source.file if self.is_near else Windows(self._source, extents), _BUFFER)
        elif self.is_near:
            try:
                file = self._free.pop()
            except IndexError:
                file = self._opened(self._source.file)
        else:
            file = self._opened(Pieces(self._source, extents))
        if rows is None or not is_large:
            table = file.read_row_group(group, columns=names, use_threads=size > _SMALL)
            if self.is_near and not is_large:
                self._free.append(file)
            return table if rows is None else table.take(pa.array(rows))
        # Images of a few rows, for example, where the file has gigabytes in one group and no index of its pages.
        found, first = [], 0
        for batch in file.iter_batches(max(about.num_rows * _PIECE // size, 1), row_groups=[group], columns=names):
            last = first + batch.num_rows
            mine = rows[np.searchsorted(rows, first) : np.searchsorted(rows, last)] - first
            if len(mine):
                found.append(batch.take(pa.array(mine)))
            if last > rows[-1]:
                break
            first = last
        return pa.Table.from_batches(found)

    def _opened(self, source, buffer_size=0):
        return pq.ParquetFile(source, metadata=self.metadata, pre_buffer=False, buffer_size=buffer_size)

    def groups(self, where):
        """The groups of rows that can have what `where` wants, by the least and largest numbers of their columns."""
        count = self.metadata.num_row_groups
        groups = range(count) if where is None else self.groups_of(self.metadata, self.schema, where)
        return [group for group in groups if self.metadata.row_group(group).num_rows]

    @staticmethod
    def groups_of(metadata, schema, where):
        footer = pa.BufferOutputStream()
        metadata.write_metadata_file(footer)
        fragment = ds.ParquetFileFormat().make_fragment(pa.BufferReader(footer.getvalue()))
        return [group.id for group in fragment.subset(where, schema=schema).row_groups]


def _packed(chunk):
    return chunk.total_compressed_size


def _unpacked(chunk):
    # What the file calls the size without compression can still be much less than that of all numbers.
    return max(chunk.total_uncompressed_size, chunk.num_values * _WIDTHS.get(chunk.physical_type, 0))


def _extent(chunk):
    """Where the bytes of a column are."""
    start = chunk.data_page_offset
    if chunk.has_dictionary_page and 0 < chunk.dictionary_page_offset < start:
        start = chunk.dictionary_page_offset
    return start, start + chunk.total_compressed_size


class Part:
    """The rows of one pixel of the sky, or of any file."""

    __slots__ = ("is_folder", "is_margin", "order", "pixel", "place")

    def __init__(self, place, order=None, pixel=None, is_folder=False, is_margin=False):
        self.place = place
        self.order = order
        self.pixel = pixel
        self.is_folder = is_folder
        self.is_margin = is_margin

    def cells(self):
        """The pixels in which its rows can be. Those of a margin are around the pixel."""
        return _sky.with_neighbours(self.order, [self.pixel]) if self.is_margin else np.array([self.pixel])

    def key(self):
        """What tells it from other parts."""
        return self.place

    def __repr__(self):
        return f"Part({self.place!r})" if self.order is None else f"Part(order={self.order}, pixel={self.pixel})"


class Reader:
    """An open part: a file, or several that count as one. It can be used by several threads.

    files: a file system of fsspec.
    sky: names of the columns with the right ascension, the declination and the pixel, and the order of the pixel.
    regions: parts of the sky, and only rows in all of them count.
    where: an expression of Arrow, and only rows for which it is true count.
    """

    def __init__(self, files, part, sky, regions=(), where=None):
        places = [part.place]
        if part.is_folder:
            found = again(lambda: files.ls(part.place, detail=False))
            places = sorted(place for place in found if place.endswith(".parquet"))
        self.files = [File(files, place) for place in places]
        self._sky, self._regions, self._where = sky, regions, where
        self._ranges = None
        for region in regions:
            ranges = np.concatenate([region.ranges(part.order, int(cell)) for cell in part.cells()])
            self._ranges = ranges if self._ranges is None else _sky.common(self._ranges, ranges)

    @property
    def schema(self):
        return self.files[0].schema

    def units(self):
        """The groups of rows that can have what is wanted: the number of a file, and that of a group in it."""
        found = [(i, group) for i, file in enumerate(self.files) for group in file.groups(self._where)]
        return found if self._ranges is None else [unit for unit in found if self._can_have(*unit)]

    def _can_have(self, i, group):
        """Whether pixels of a group are in the ranges, as far as the file says."""
        file = self.files[i]
        for leaf in file.leaves([self._sky.pixel]):
            known = file.metadata.row_group(group).column(leaf).statistics
            if known is not None and known.has_min_max:
                ranges = self._sky.coarse(self._ranges)
                return bool(((ranges[:, 0] <= known.max) & (ranges[:, 1] > known.min)).any())
        return True

    def rows(self, unit):
        """How many rows a unit has in the file."""
        return self.files[unit[0]].metadata.row_group(unit[1]).num_rows

    def size(self, unit, names):
        """About how much memory a unit needs."""
        size = self.files[unit[0]].size(unit[1], self.schema.names if names is None else names, unpacked=True)
        # Some of the rows of a large one come in pieces.
        return size if self._where is None and not self._regions else min(size, _LARGE)

    def nothing(self, names):
        """A table without rows."""
        return shape(self.schema, names).empty_table()

    def find(self, unit):
        """Which rows of a unit are wanted: their sorted numbers, or None for all, and the columns that were read for
        that. This is for `take` and `count`."""
        if not self._regions and self._where is None:
            return None, None
        file, group = self.files[unit[0]], unit[1]
        count = file.metadata.row_group(group).num_rows
        names, has_pixels = [], self._sky.pixel in file.schema.names
        for region in self._regions:
            names += [self._sky.pixel] if has_pixels and isinstance(region, _sky.Ranges) else self._sky.columns()
        if self._where is not None:
            names += names_in(self._where, file.schema.names)
        names = list(dict.fromkeys(names))
        rows = self._between(file, group, names, count) if self._regions and has_pixels else None
        table = file.read(group, names, rows)
        rows = np.arange(count) if rows is None else rows
        is_in = np.ones(len(rows), bool)
        for region in self._regions:
            if has_pixels and isinstance(region, _sky.Ranges):
                is_in &= _sky.within(self._sky.coarse(region.all), table[self._sky.pixel].to_numpy())
            else:
                is_in &= region.has(*self._sky.places(table))
        if not is_in.all():
            table, rows = table.filter(pa.array(is_in)), rows[is_in]
        if self._where is not None:
            table = wanted(table.append_column(_ROW, pa.array(rows)), self._where)
            rows = table[_ROW].to_numpy()
        return None if len(rows) == count else rows, table

    def _between(self, file, group, names, count):
        """The rows of the pages that have pixels in the ranges, if it is worth to look for them."""
        leaves = file.leaves([self._sky.pixel])
        if file.is_small(group, names) or not (pages := file.pages(group, leaves)):
            return None
        rows = pages.rows_between(group, leaves[0], self._sky.coarse(self._ranges))
        return rows if 2 * len(rows) <= count else None

    def count(self, unit, found):
        """How many rows `find` has found."""
        return self.rows(unit) if found[0] is None else len(found[0])

    def numbers(self, unit, found):
        """The numbers of these rows within the unit, which are the same whatever else is wanted."""
        return np.arange(self.rows(unit)) if found[0] is None else found[0]

    def take(self, unit, found, names=None, some=None):
        """A table with some columns, or all of them, of the rows that `find` has found, or of `some` of those, which
        are sorted. It reads only what `find` has not."""
        file, group = self.files[unit[0]], unit[1]
        rows, known = found
        names = file.schema.names if names is None else list(dict.fromkeys(names))
        check(names, file.schema)
        read = () if known is None else known.column_names
        old, new = [name for name in names if name in read], [name for name in names if name not in read]
        if some is not None:
            rows = some if rows is None else rows[some]
            known = known.take(pa.array(some)) if old else None
        table = file.read(group, new, rows) if new or not old else known.select(old)
        if new:
            for name in old:
                table = table.append_column(known.schema.field(name), known[name])
        return in_order(table, names)


class Sky:
    """What a catalog calls the columns with places."""

    def __init__(self, properties):
        self.ra = properties.get("hats_col_ra")
        self.dec = properties.get("hats_col_dec")
        self.pixel = properties.get("hats_col_healpix", PIXEL)
        # Tables that link two catalogs can have pixels only, whose middles are good enough.
        self.has_places = (
            self.ra is not None
            and self.dec is not None
            or "hats_col_healpix" in properties
            or properties.get("dataproduct_type") in ("association", "map")
        )
        # So many bits less than those of the finest order do its pixels have.
        self.shift = 2 * (_sky.FINEST - int(properties.get("hats_col_healpix_order", _sky.FINEST)))

    def columns(self):
        """The names of the columns that `places` needs."""
        return [self.pixel] if self.ra is None or self.dec is None else [self.ra, self.dec]

    def places(self, table):
        """The right ascensions and declinations of rows in degrees."""
        if self.ra is None or self.dec is None:
            return _sky.degrees_of(_sky.centers(_sky.FINEST - self.shift // 2, table[self.pixel].to_numpy()))
        return table[self.ra].to_numpy(), table[self.dec].to_numpy()

    def finest(self, names):
        """The name of the column with pixels of the finest order, in a list that is empty without one."""
        return [self.pixel] if not self.shift and self.pixel in names else []

    def pixels(self, table):
        """The pixels of the finest order for rows, from that column, or from their places."""
        if self.finest(table.column_names):
            return table[self.pixel].to_numpy()
        return _sky.pixels(_sky.FINEST, *self.places(table)).numpy()

    def coarse(self, ranges):
        """Ranges of the finest order as those of the order that the column has."""
        if not self.shift:
            return ranges
        return _sky.united(ranges[:, 0] >> self.shift, (ranges[:, 1] - 1 >> self.shift) + 1)

    def fine(self, ranges):
        """The other way round."""
        return ranges << self.shift


def split(name, names):
    """The column to which a name such as "lightcurve.mag" belongs, and the steps from there. Columns can have dots in
    their names too. `names` is a dict for those who ask often, because some catalogs have thousands of columns."""
    top = name
    while top not in names:
        top, dot, _ = top.rpartition(".")
        if not dot:
            raise KeyError(f"there is no column {name}, but {', '.join(names)}")
    return top, name[len(top) + 1 :].split(".") if top != name else []


def has(kind, steps):
    """Whether a type has a part."""
    for step in steps:
        if not pa.types.is_struct(kind) or kind.get_field_index(step) < 0:
            return False
        kind = kind.field(step).type
    return True


def check(names, schema):
    """An error for names that are not there. A name can go into a struct, such as "lightcurve.mag"."""
    known = dict.fromkeys(schema.names)
    for name in names:
        top, steps = split(name, known)
        if not has(schema.field(top).type, steps):
            raise KeyError(f"there is no column {name}, and {top} is a {schema.field(top).type}")


def shape(schema, names=None):
    """The columns and types that some names give. Of a struct, it has only the parts that somebody asked for."""
    names = schema.names if names is None else names
    check(names, schema)
    wanted, known = {}, dict.fromkeys(schema.names)
    for name in names:
        top, steps = split(name, known)
        wanted.setdefault(top, []).append(steps)
    return pa.schema([(top, _less(schema.field(top).type, paths)) for top, paths in wanted.items()])


def _less(kind, paths):
    if [] in paths:
        return kind
    fields = [(field, [path[1:] for path in paths if path[0] == field.name]) for field in kind]
    return pa.struct([(field.name, _less(field.type, some)) for field, some in fields if some])


def names_in(where, names):
    # Arrow has no function for this. A name too much only costs time.
    text = str(where)
    return [name for name in names if name in text]


def wanted(table, where):
    """The rows for which an expression is true."""
    if table.num_rows > _FEW:
        return table.filter(where)
    steps = ("table_source", acero.TableSourceNodeOptions(table)), ("filter", acero.FilterNodeOptions(where))
    return acero.Declaration.from_sequence([acero.Declaration(*step) for step in steps]).to_table(use_threads=False)


def below(tables):
    """Tables below each other. Files of one catalog can differ in what may lack a value, as those of CDS do."""
    return pa.concat_tables(tables, promote_options="permissive")


def in_order(table, names):
    """Only what was asked for. Arrow has the columns in the order of the file."""
    known = dict.fromkeys(table.column_names)
    return table.select(list(dict.fromkeys(split(name, known)[0] for name in names)))

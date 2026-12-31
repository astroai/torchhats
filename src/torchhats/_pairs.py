"""Two catalogs side by side: rows that are close to each other on the sky, or that have the same number."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from . import _sky
from ._catalog import Catalog
from ._match import match
from ._read import check, in_order, names_in

# Groups of the first catalog are matched together until they have so many rows, because the second one is read for each.
_TOGETHER = 1 << 18
# Places with 32 bits are wrong by some hundredths of an arcsecond, so their pixels can be too.
_ROUNDED = 0.2
# A second catalog has only so few parts if it is worth to read where its rows are, before the first one.
_FEW = 16
_CELLS = 1 << 13
# So many files of the second catalog are read at once for each group of the first one.
_AT_ONCE = 4
_ROW = "__row"
_DISTANCE = "_dist_arcsec"


class Near:
    """Pairs by their places."""

    def __init__(self, arcsec, neighbours, beyond):
        # An early error, with the words of `match`.
        match([0.0], [0.0], [0.0], [0.0], arcsec, neighbours=neighbours, beyond=beyond)
        self.arcsec, self.neighbours, self.beyond = arcsec, neighbours, beyond

    def names(self, left, right):
        """The columns that it needs of both catalogs."""
        return [left.ra, left.dec], [right.ra, right.dec]

    def pairs(self, left, right):
        """The rows of pairs in two tables with these columns, and how far they are from each other."""
        places = [column.to_numpy() for column in (*left.columns, *right.columns)]
        return [made.numpy() for made in match(*places, self.arcsec, neighbours=self.neighbours, beyond=self.beyond)]


class Same:
    """Pairs by the values of a column."""

    def __init__(self, left, right, arcsec):
        self.left, self.right, self.arcsec = left, right, arcsec

    def names(self, left, right):
        return [self.left, left.ra, left.dec], [self.right, right.ra, right.dec]

    def pairs(self, left, right):
        one, other = self._codes(left[0], right[0])
        order = np.argsort(other, kind="stable")
        first, last = (np.searchsorted(other[order], one, side) for side in ("left", "right"))
        # A row without a value belongs to none, not even to others without one.
        last = np.where(one < 0, first, last)
        rows = np.repeat(np.arange(len(one)), last - first)
        others = order[
            np.arange(len(rows)) + np.repeat(first - (np.cumsum(last - first) - (last - first)), last - first)
        ]
        places = [table[i].to_numpy() for table in (left, right) for i in (1, 2)]
        here, there = _sky.vectors(*places[:2]), _sky.vectors(*places[2:])
        return rows, others, np.degrees(_sky.distances(here[rows], there[others])) * 3600

    def _codes(self, one, other):
        """A number for each value of two columns, the same for those that are equal, and -1 for those that lack one."""
        both = []
        for column in (one, other):
            if pa.types.is_dictionary(column.type):
                column = column.cast(column.type.value_type)
            if pa.types.is_floating(column.type):
                column = pc.if_else(pc.is_nan(column), None, column)
            both.append(pa.table({"values": column}))
        try:
            values = pa.concat_tables(both, promote_options="permissive")["values"]
        except pa.ArrowException as error:
            kinds = f"{self.left} has the type {one.type}, and {self.right} the type {other.type}"
            raise TypeError(f"{kinds}, so no two of them are the same") from error
        codes = values.combine_chunks().dictionary_encode().indices.fill_null(-1).to_numpy()
        return codes[: len(one)], codes[len(one) :]


class Pairs(Catalog):
    """The rows of a catalog with those of another one that belong to them.

    It is a catalog like any other: `batches` and `read` have the columns of the first catalog under their names, and
    those of the second one behind its name and a dot. The first one decides about the parts, the regions and the order.
    For each part, the second catalog is read around it, also over the edges of its own parts, so no pair is lost. If it
    has a margin that is wide enough, that is read for the edges, because it is smaller.
    """

    def __init__(self, left, right, name, how_to_match, how, lists):
        if type(right) is not Catalog:
            raise TypeError(
                "the second catalog cannot be made of pairs. Match them one after another, with the first one"
            )
        if how not in ("inner", "left"):
            raise ValueError('how is "inner" or "left"')
        for catalog in (left, right):
            if catalog._sky.ra is None or catalog._sky.dec is None or any(part.order is None for part in catalog.parts):
                raise ValueError("only catalogs of HATS say where their rows are on the sky")
        self.right, self.name = right, name
        self.match, self.how, self.lists = how_to_match, how, lists
        self._radius = np.radians((how_to_match.arcsec + _ROUNDED) / 3600)
        margin = right.margin
        is_wide = margin is not None and float(margin.properties.get("hats_margin_threshold", 0)) >= how_to_match.arcsec
        self._edges = {(part.order, part.pixel): part for part in margin.parts} if is_wide else None
        # Where the parts of the second catalog are, in the order of the sky.
        order = np.argsort([part.pixel << 2 * (_sky.FINEST - part.order) for part in right.parts])
        self._others = [right.parts[i] for i in order]
        ranges = [_sky.ranges_of(part.order, [part.pixel])[0] for part in self._others]
        self._places = np.array(ranges, np.int64).reshape(-1, 2)
        self._whole = _sky.united(*self._places.T)
        self._near = _sky.Ranges(self._everything_near())
        self.left = left
        if how == "inner":
            # Only rows near the second catalog can have a neighbour there, so the others are not read.
            self.left = left.search(self._near)
            if len(self._others) <= min(_FEW, len(self.left.parts) - 1):
                # Its parts can be large and have little. Then it is worth to look where its rows are.
                self._near = _sky.Ranges(self._everything_near(right._pixels()))
                self.left = left.search(self._near)
        super().__init__(left._files, self.left.parts, left.properties, left._library, left._device)
        self._collection, self._is_whole, self._example = left._collection, False, left._example

    def _everything_near(self, pixels=None):
        """Ranges of all places from which a part of the second catalog, or one of its rows, is not too far."""
        if pixels is not None:
            order, cells = _cells(pixels, self._radius)
            return _sky.ranges_of(order, _sky.with_neighbours(order, cells))
        found = [self._whole]
        orders, pixels = (
            np.array([getattr(part, name) for part in self._others], np.int64) for name in ("order", "pixel")
        )
        for order in np.unique(orders):
            some = pixels[orders == order]
            # Those with others on all sides have nothing new around them, and most parts of a large survey are such.
            outside = _sky.without(_sky.ranges_of(order, _sky.with_neighbours(order, some)), self._whole)
            some = some[np.isin(some, _sky.with_neighbours(order, _sky.cells_of(order, outside)))]
            if len(some):
                found.append(_sky.around(order, some, self._radius, order + 5))
        return _sky.either(*found)

    def search(self, region):
        left = self.left.search(region)
        return self._with(left=left, parts=left.parts)

    def find(self, column, values):
        left = self.left.find(column, values)
        return self._with(left=left, parts=left.parts)

    def _reader(self, part):
        return _PairReader(self, part)

    def _around(self, part, pixels):
        """The parts of the second catalog that can have rows for places in some pixels of the finest order, each with a
        catalog of these rows."""
        order, cells = _cells(pixels, self._radius)
        mine, wanted = (_sky.ranges_of(order, some) for some in (cells, _sky.with_neighbours(order, cells)))
        at = np.searchsorted(wanted[:, 1], self._places[:, 0], "right")
        touched = np.flatnonzero(np.append(wanted[:, 0], _sky.ranges_of(0, [11])[0, 1])[at] < self._places[:, 1])
        found = []
        main = [i for i in touched if self._places[i, 0] <= mine[0, 0] and mine[-1, 1] <= self._places[i, 1]]
        if main and len(touched) > 1 and self._edges is not None:
            # One part has all of these places, and its margin what is around it. That can also have rows of parts that
            # this catalog does not have, for example a copy of a part of the sky, and those do not count.
            outside = _sky.without(_sky.common(wanted, self._whole), self._places[main])
            other = self._others[main[0]]
            touched = main
            if (edge := self._edges.get((other.order, other.pixel))) is not None:
                found.append((self.right.margin, edge, outside))
        for i in touched:
            found.append((self.right, self._others[i], _sky.common(wanted, self._places[i : i + 1])))
        for catalog, one, ranges in found:
            size = 1 << 2 * (_sky.FINEST - one.order)
            is_all = catalog is self.right and (ranges[:, 1] - ranges[:, 0]).sum() == size
            yield catalog if is_all else catalog._with(_regions=(*catalog._regions, _sky.Ranges(ranges))), one


def _all(work, things):
    """The same work for several things at once, in their order."""
    things = list(things)
    if len(things) < 2:
        return [work(one) for one in things]
    with ThreadPoolExecutor(min(len(things), _AT_ONCE), "torchhats") as pool:
        return list(pool.map(work, things))


def _cells(pixels, radius):
    """An order, and the pixels of it that have some pixels of the finest order. Everything within a radius of them is in
    these cells and those around them. They are as fine as that allows, but not very many."""
    order = max(_sky.order_for(radius), 0)
    cells = _sky.distinct(pixels >> 2 * (_sky.FINEST - order))
    while len(cells) > _CELLS and order:
        order -= 1
        cells = _sky.distinct(cells >> 2)
    return order, cells


class _Rows:
    """Some columns of the rows of several groups, pairs of a reader and a unit, one after another."""

    def __init__(self, groups, names):
        self._pieces, tables, count = [], [], 0

        def read(group):
            reader, unit = group
            found = reader.find(unit)
            return reader, unit, found, reader.take(unit, found, names)

        for reader, unit, found, table in _all(read, groups):
            if table.num_rows:
                self._pieces.append((reader, unit, found, count))
                tables.append(table)
                count += table.num_rows
        self._keys = pa.concat_tables(tables) if tables else None
        self.count = count

    def keys(self, names, nothing):
        return self._keys.select(names) if self._keys is not None else nothing(names)

    def table(self, names, rows, nothing):
        """Columns of some rows, which can come several times. A row of -1 has no values."""
        some, places = np.unique(rows[rows >= 0], return_inverse=True)
        known = [name for name in names if self._keys is not None and name in self._keys.column_names]
        new = [name for name in names if name not in known]
        jobs = []
        for i, (reader, unit, found, start) in enumerate(self._pieces if new else ()):
            stop = self._pieces[i + 1][3] if i + 1 < len(self._pieces) else self.count
            mine = some[np.searchsorted(some, start) : np.searchsorted(some, stop)] - start
            if len(mine):
                jobs.append(partial(reader.take, unit, found, new, None if len(mine) == stop - start else mine))
        tables = _all(lambda job: job(), jobs)
        table = pa.concat_tables(tables) if tables else nothing(new) if new or not known else None
        if known:
            keys = self._keys.select(known).take(pa.array(some))
            for name in known if table is not None else ():
                table = table.append_column(keys.schema.field(name), keys[name])
            table = keys if table is None else table
        at = np.full(len(rows), -1)
        at[rows >= 0] = places
        if len(at) == table.num_rows and (at == np.arange(len(at))).all():
            return in_order(table, names)
        return in_order(table.take(pa.array(at, mask=at < 0)), names)


class _Found(NamedTuple):
    """Pairs in a part. In `lists`, `offsets` say which of them belong to each row."""

    mine: _Rows
    others: _Rows
    left: np.ndarray
    right: np.ndarray
    arcsec: np.ndarray
    offsets: np.ndarray | None


class _PairReader:
    """The pairs of one part, with what `Reader` can do. A unit is some of the units of the first catalog."""

    def __init__(self, pairs, part):
        self._pairs, self._part = pairs, part
        self._left = pairs.left._reader(part)
        self._sample = None

    def units(self):
        found, count = [], _TOGETHER
        for unit in self._left.units():
            if count >= _TOGETHER:
                found.append(())
                count = 0
            found[-1] += (unit,)
            count += self._left.rows(unit)
        return found

    def rows(self, unit):
        """How many rows the first catalog has for a unit. Nobody knows the number of pairs yet."""
        return sum(self._left.rows(one) for one in unit)

    def size(self, unit, names):
        mine = None if names is None else self._split(names)[0]
        return sum(self._left.size(one, mine) for one in unit)

    def _other(self):
        """Any part of the second catalog, for its columns."""
        if self._sample is None:
            self._sample = self._pairs.right._any_reader()
        return self._sample

    @property
    def schema(self):
        name = self._pairs.name
        others = [field.with_name(f"{name}.{field.name}") for field in self._other().schema]
        others.append(pa.field(f"{name}.{_DISTANCE}", pa.float64()))
        if self._pairs.lists:
            others = [pa.field(field.name, pa.large_list(field.type)) for field in others]
        return pa.schema([*self._left.schema, *others])

    def _split(self, names):
        """The names of columns for each of the two catalogs, without the name of the second one, and whether somebody
        wants the distance."""
        start = f"{self._pairs.name}."
        if names is None:
            return list(self._left.schema.names), list(self._other().schema.names), True
        # A column of the first catalog can have a dot in its name too.
        others = [name for name in names if name.startswith(start) and name not in self._left.schema.names]
        mine = [name for name in names if name not in others]
        others = [name.removeprefix(start) for name in others]
        return mine, [name for name in others if name != _DISTANCE], _DISTANCE in others

    def find(self, unit):
        pairs = self._pairs
        mine, others = pairs.match.names(pairs.left._sky, pairs.right._sky)
        pixel = pairs.left._sky.finest(self._left.schema.names)
        rows = _Rows([(self._left, one) for one in unit], mine + pixel)
        here = rows.keys(mine + pixel, self._left.nothing)
        pixels = pairs.left._sky.pixels(here)
        near = np.flatnonzero(_sky.within(pairs._near.all, pixels))
        around = pairs._around(self._part, pixels[near]) if len(near) else ()
        readers = _all(lambda some: some[0]._reader(some[1]), around)
        other = _Rows([(reader, one) for reader in readers for one in reader.units()], others)
        if other.count:
            here = here.select(mine)
            here = here if len(near) == rows.count else here.take(pa.array(near))
            left, right, arcsec = pairs.match.pairs(here, other.keys(others, None))
            left = near[left]
        else:
            left, right, arcsec = np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0)
        if pairs.lists:
            counts = np.bincount(left, minlength=rows.count)
            left = np.arange(rows.count) if pairs.how == "left" else np.flatnonzero(counts)
            found = _Found(rows, other, left, right, arcsec, np.append(0, np.cumsum(counts[left])))
        else:
            if pairs.how == "left":
                alone = np.flatnonzero(np.bincount(left, minlength=rows.count) == 0)
                left, right = np.append(left, alone), np.append(right, np.full(len(alone), -1))
                order = np.argsort(left, kind="stable")
                left, right, arcsec = left[order], right[order], np.append(arcsec, np.full(len(alone), np.nan))[order]
            found = _Found(rows, other, left, right, arcsec, None)
        if pairs._where is None:
            return found
        table = self.take(unit, found, names_in(pairs._where, self.schema.names))
        wanted = table.append_column(_ROW, pa.array(np.arange(table.num_rows))).filter(pairs._where)[_ROW].to_numpy()
        return self._some(found, wanted)

    @staticmethod
    def _some(found, rows):
        """Only some of the rows of what was found."""
        if found.offsets is None:
            return found._replace(left=found.left[rows], right=found.right[rows], arcsec=found.arcsec[rows])
        starts, counts = found.offsets[rows], np.diff(found.offsets)[rows]
        offsets = np.append(0, np.cumsum(counts))
        others = np.arange(offsets[-1]) + np.repeat(starts - offsets[:-1], counts)
        return found._replace(
            left=found.left[rows], right=found.right[others], arcsec=found.arcsec[others], offsets=offsets
        )

    def count(self, unit, found):
        return len(found.left)

    def nothing(self, names):
        nothing = np.empty(0, np.int64)
        none = _Rows((), [])
        offsets = np.zeros(1, np.int64) if self._pairs.lists else None
        return self.take(0, _Found(none, none, nothing, nothing, np.empty(0), offsets), names)

    def take(self, unit, found, names=None, some=None):
        if some is not None:
            found = self._some(found, some)
        names = self.schema.names if names is None else list(dict.fromkeys(names))
        mine, others, with_distance = self._split(names)
        check(mine, self._left.schema)
        check(others, self._other().schema)
        table = found.mine.table(mine, found.left, self._left.nothing) if mine else None
        columns = dict(zip(table.column_names, table.columns)) if mine else {}
        if others:
            table = found.others.table(others, found.right, self._other().nothing)
            for name, column in zip(table.column_names, table.columns):
                columns[f"{self._pairs.name}.{name}"] = self._listed(column, found)
        if with_distance:
            distance = pa.array(found.arcsec, mask=np.isnan(found.arcsec))
            columns[f"{self._pairs.name}.{_DISTANCE}"] = self._listed(distance, found)
        # In the order in which somebody asked for them, where parts of a column come with the first one.
        order = [next(made for made in columns if name == made or name.startswith(f"{made}.")) for name in names]
        return pa.table({name: columns[name] for name in dict.fromkeys(order)})

    def _listed(self, column, found):
        if found.offsets is None:
            return column
        if isinstance(column, pa.ChunkedArray):
            column = column.combine_chunks() if column.num_chunks != 1 else column.chunk(0)
            if isinstance(column, pa.ChunkedArray):
                column = pa.array([], column.type) if not column.num_chunks else pa.concat_arrays(column.chunks)
        return pa.LargeListArray.from_arrays(pa.array(found.offsets), column)

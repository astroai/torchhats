"""Two catalogs side by side: rows that are close to each other on the sky, or that have the same number."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property, partial
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from . import _sky
from ._catalog import _JOINED, Catalog
from ._match import match
from ._read import below, check, in_order, names_in, shape, split, wanted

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

    has_distance = True

    def names(self, left, right):
        """The columns that it needs of both catalogs."""
        return left.columns(), right.columns()

    def pairs(self, left, right, one, other):
        """The rows of pairs in two tables with these columns, and how far they are from each other."""
        places = [*left.places(one), *right.places(other)]
        return [made.numpy() for made in match(*places, self.arcsec, neighbours=self.neighbours, beyond=self.beyond)]

    def around(self, catalog):
        return _Around(catalog, self.arcsec)


class Same:
    """Pairs by the values of a column."""

    def __init__(self, left, right, arcsec, has_distance=True):
        if not arcsec > 0:
            raise ValueError("the distance is above 0")
        self.left, self.right, self.arcsec, self.has_distance = left, right, arcsec, has_distance

    def names(self, left, right):
        return [self.left, *left.columns()], [self.right, *right.columns()]

    def pairs(self, left, right, one, other):
        here, there = (_sky.vectors(*sky.places(table)) for sky, table in ((left, one), (right, other)))
        one, other = self._codes(one[self.left], other[self.right])
        order = np.argsort(other, kind="stable")
        first, last = (np.searchsorted(other[order], one, side) for side in ("left", "right"))
        # A row without a value belongs to none, not even to others without one.
        last = np.where(one < 0, first, last)
        rows = np.repeat(np.arange(len(one)), last - first)
        others = order[
            np.arange(len(rows)) + np.repeat(first - (np.cumsum(last - first) - (last - first)), last - first)
        ]
        arcsec = np.degrees(_sky.distances(here[rows], there[others])) * 3600
        # Farther ones are here only by chance, because of others that are near.
        is_near = arcsec <= self.arcsec
        return rows[is_near], others[is_near], arcsec[is_near]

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
            values = below(both)["values"]
        except pa.ArrowException as error:
            kinds = f"{self.left} has the type {one.type}, and {self.right} the type {other.type}"
            raise TypeError(f"{kinds}, so no two of them are the same") from error
        codes = values.combine_chunks().dictionary_encode().indices.fill_null(-1).to_numpy()
        return codes[: len(one)], codes[len(one) :]

    def around(self, catalog):
        return _Around(catalog, self.arcsec)


class Under:
    """Pairs with the row of a map in whose pixel a place is. A row of a map stands for all places from its pixel on to
    that of the next row in the same part, or to the end of its pixel of an order."""

    def __init__(self, order):
        if order is not None and not 0 <= order <= _sky.FINEST:
            raise ValueError(f"HEALPix has the orders from 0 to {_sky.FINEST}")
        self.arcsec, self.order = 0.0, order

    has_distance = False

    def names(self, left, right):
        return left.columns(), [right.pixel]

    def pairs(self, left, right, one, other):
        pixels, cells = left.pixels(one), other[right.pixel].to_numpy() << right.shift
        order = np.argsort(cells, kind="stable")
        at = np.searchsorted(cells[order], pixels, "right") - 1
        rows = np.flatnonzero(at >= 0)
        others = order[at[rows]]
        is_there = self._parts(pixels[rows]) == self._parts(cells[others])
        if self.order is not None:
            shift = 2 * (_sky.FINEST - self.order)
            is_there &= pixels[rows] >> shift == cells[others] >> shift
        rows, others = rows[is_there], others[is_there]
        return rows, others, np.full(len(rows), np.nan)

    def _parts(self, pixels):
        return np.searchsorted(self.starts, pixels, "right")

    def around(self, catalog):
        made = _Under(catalog)
        self.starts = made.places[:, 0]
        return made


class _Around:
    """Finds the parts of a catalog that can have rows near some places."""

    def __init__(self, catalog, arcsec):
        self.catalog = catalog
        self._radius = np.radians((arcsec + _ROUNDED) / 3600)
        margin = catalog.margin
        is_wide = margin is not None and float(margin.properties.get("hats_margin_threshold", 0)) >= arcsec
        self._margin = margin if is_wide else None
        self._edges = {(part.order, part.pixel): part for part in margin.parts} if is_wide else {}
        # Where the parts are, in the order of the sky. Those of several catalogs together can overlap.
        order = np.argsort([part.pixel << 2 * (_sky.FINEST - part.order) for part in catalog.parts], kind="stable")
        self.parts = [catalog.parts[i] for i in order]
        ranges = [_sky.ranges_of(part.order, [part.pixel])[0] for part in self.parts]
        self.places = np.array(ranges, np.int64).reshape(-1, 2)
        self._whole = _sky.united(*self.places.T)

    def everything(self, pixels=None):
        """Ranges of all places from which a part, or one of its rows with these pixels, is not too far."""
        if pixels is not None:
            order, cells = _cells(pixels, self._radius)
            return _sky.ranges_of(order, _sky.with_neighbours(order, cells))
        found = [self._whole]
        orders, pixels = (
            np.array([getattr(part, name) for part in self.parts], np.int64) for name in ("order", "pixel")
        )
        for order in np.unique(orders):
            some = pixels[orders == order]
            # Those with others on all sides have nothing new around them, and most parts of a large survey are such.
            outside = _sky.without(_sky.ranges_of(order, _sky.with_neighbours(order, some)), self._whole)
            some = some[np.isin(some, _sky.with_neighbours(order, _sky.cells_of(order, outside)))]
            if len(some):
                found.append(_sky.around(order, some, self._radius, order + 5))
        return _sky.either(*found)

    def of(self, pixels):
        """The parts that can have rows near places in some pixels of the finest order, each with a catalog of these
        rows, in the order of the sky."""
        order, cells = _cells(pixels, self._radius)
        mine, wanted = (_sky.ranges_of(order, some) for some in (cells, _sky.with_neighbours(order, cells)))
        touched = np.flatnonzero(_sky.touched(wanted, *self.places.T))
        found = []
        main = [i for i in touched if self.places[i, 0] <= mine[0, 0] and mine[-1, 1] <= self.places[i, 1]]
        if main and len(touched) > 1 and self._margin is not None:
            # One part has all of these places, and its margin what is around it. That can also have rows of parts that
            # this catalog does not have, for example a copy of a part of the sky, and those do not count.
            outside = _sky.without(_sky.common(wanted, self._whole), self.places[main])
            other = self.parts[main[0]]
            touched = main
            if (edge := self._edges.get((other.order, other.pixel))) is not None:
                found.append((self._margin, edge, outside))
        for i in touched:
            found.append((self.catalog, self.parts[i], _sky.common(wanted, self.places[i : i + 1])))
        for catalog, one, ranges in found:
            size = 1 << 2 * (_sky.FINEST - one.order)
            is_all = catalog is self.catalog and (ranges[:, 1] - ranges[:, 0]).sum() == size
            yield catalog if is_all else catalog._within(ranges), one


class _Under(_Around):
    """Finds the parts of a map in which some places are, with the rows that begin before the last of these."""

    def __init__(self, catalog):
        super().__init__(catalog, 0.0)
        if (self.places[1:, 0] < self.places[:-1, 1]).any():
            raise ValueError("the parts of a map do not overlap")
        self._margin = None

    def everything(self, pixels=None):
        return self._whole

    def of(self, pixels):
        for i in np.flatnonzero(_sky.touched(_sky.ranges_of(_sky.FINEST, _sky.distinct(pixels)), *self.places.T)):
            first, last = self.places[i]
            # Whole pixels of a coarse order, because the column can have such.
            last = min(((pixels[pixels < last].max() >> 2 * _sky.FINEST - 20) + 1) << 2 * _sky.FINEST - 20, last)
            yield self.catalog._within(np.array([[first, last]])), self.parts[i]


class Pairs(Catalog):
    """The rows of a catalog with those of another one that belong to them.

    It is a catalog like any other: `batches` and `read` have the columns of the first catalog under their names, and
    those of the second one behind its name and a dot. The first one decides about the parts, the regions and the order.
    For each part, the second catalog is read around it, also over the edges of its own parts, so no pair is lost. If it
    has a margin that is wide enough, that is read for the edges, because it is smaller.
    """

    def __init__(self, left, right, name, how_to_match, how, lists):
        for catalog in (left, right):
            if not catalog._sky.has_places or any(part.order is None for part in catalog.parts):
                raise ValueError("only catalogs of HATS say where their rows are on the sky")
        before = left
        while isinstance(before, Pairs):
            if before.name == name:
                raise ValueError(f"there would be two parts called {name}")
            before = before.left
        self.right, self.name = right, name
        self.match, self.how, self.lists = how_to_match, how, lists
        self._around = how_to_match.around(right)
        self._near = _sky.Ranges(self._around.everything())
        self.left = left
        if how == "inner":
            # Only rows near the second catalog can have a neighbour there, so the others are not read.
            self.left = left.search(self._near)
            if len(right.parts) <= min(_FEW, len(self.left.parts) - 1) and not isinstance(how_to_match, Under):
                # Its parts can be large and have little. Then it is worth to look where its rows are.
                self._near = _sky.Ranges(self._around.everything(right._pixels()))
                self.left = left.search(self._near)
        super().__init__(left._files, self.left.parts, left.properties, left._library, left._device)
        self._collection, self._is_whole, self._example = left._collection, False, left._example

    def _of(self, left):
        return self._with(left=left, parts=left.parts)

    def search(self, region):
        return self._of(self.left.search(region))

    def find(self, column, values):
        return self._of(self.left.find(column, values))

    def _only(self, parts):
        return self._of(self.left._only(parts))

    def _within(self, ranges):
        return self._of(self.left._within(ranges))

    @property
    def margin(self):
        """Pairs have none."""
        return None

    def _reader(self, part):
        return _PairReader(self, part)

    def statistics(self, columns=None):
        """Those of all rows of both catalogs in these parts, whether they are in a pair or not."""
        mine, others = None, None
        if columns is not None:
            start = f"{self.name}."
            others = [name.removeprefix(start) for name in columns if name.startswith(start)]
            mine = [name for name in columns if not name.startswith(start)]
        found = self.left.statistics(mine) if mine is None or mine else {}
        if others is None or others:
            found |= {f"{self.name}.{name}": known for name, known in self.right.statistics(others).items()}
        return found


def paired(left, right, name, how_to_match, how, lists):
    """What `Catalog.crossmatch` and `Catalog.join` return."""
    if how not in ("inner", "left", "outer"):
        raise ValueError('how is "inner", "left" or "outer"')
    if how != "outer":
        return Pairs(left, right, name, how_to_match, how, lists)
    if lists:
        raise ValueError(
            'with lists=True, how is "inner" or "left", because the rows of the second catalog have no list'
        )
    from ._together import Together, member, places

    pairs = Pairs(left, right, name, how_to_match, "left", False)
    if left._sky.ra is None or right._sky.ra is None:
        raise ValueError('how="outer" needs columns with the places in both catalogs')
    members = [
        member(pairs, partial(_with_places, left._sky)),
        member(_Alone(pairs), partial(_with_name, right._sky, name)),
    ]
    return Together(members, left.properties | places("_ra", "_dec"))


def linked(left, right, name, through, how, lists, arcsec):
    """Pairs of two catalogs through a third one, which has the numbers of both."""
    if how == "outer" or lists:
        raise ValueError('through an association catalog, how is "inner" or "left", and there are no lists')
    names = [through.properties.get(key) for key in _JOINED]
    if None in names:
        raise ValueError("this is no association catalog: its properties do not say which columns belong together")
    # The places of the two rows can be as far from each other as the catalog says.
    arcsec = max(arcsec, 1.01 * float(through.properties.get("hats_assn_max_separation") or 0))
    link = f"{name}_link"
    # How far the association itself is does not matter, and those of LSDB have a column with the distance of the rows.
    first = paired(left, through, link, Same(names[0], names[1], arcsec, has_distance=False), how, False)
    return paired(first, right, name, Same(f"{link}.{names[2]}", names[3], arcsec), how, False)


def _with_places(sky, names):
    return {**{name: name for name in names}, "_ra": sky.ra, "_dec": sky.dec}


def _with_name(sky, name, names):
    made = {f"{name}.{one}": one for one in names} | {"_ra": sky.ra, "_dec": sky.dec}
    return made | {one: one for one in sky.finest(names)}


class _Alone(Catalog):
    """The rows of the second catalog that are in no pair."""

    def __init__(self, pairs):
        right = pairs.right
        super().__init__(right._files, right.parts, right.properties, right._library, right._device)
        self._is_whole = False
        self.wanted, self.pairs = right, pairs
        self._around = pairs.match.around(pairs.left)
        self._near = _sky.Ranges(self._around.everything())

    def _of(self, wanted):
        return self._with(wanted=wanted, parts=wanted.parts)

    def search(self, region):
        return self._of(self.wanted.search(region))

    def find(self, column, values):
        return self._of(self.wanted.find(column, values))

    def where(self, expression):
        return self._of(self.wanted.where(expression))

    def _only(self, parts):
        return self._of(self.wanted._only(parts))

    def _within(self, ranges):
        return self._of(self.wanted._within(ranges))

    @property
    def margin(self):
        return None

    def _reader(self, part):
        return _AloneReader(self, part)

    def statistics(self, columns=None):
        return self.wanted.statistics(columns)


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
        self._keys = below(tables) if tables else None
        self.count = count

    def keys(self, names, nothing):
        return self._keys.select(names) if self._keys is not None else nothing(names)

    def numbers(self, rows):
        """Of some sorted rows, for each of the groups with any: its reader, its unit, and their numbers there."""
        for i, (reader, unit, found, start) in enumerate(self._pieces):
            stop = self._pieces[i + 1][3] if i + 1 < len(self._pieces) else self.count
            mine = rows[np.searchsorted(rows, start) : np.searchsorted(rows, stop)] - start
            if len(mine):
                yield reader, unit, reader.numbers(unit, found)[mine]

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
        table = below(tables) if tables else nothing(new) if new or not known else None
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


def _together(reader):
    """The units of a reader in groups that are large enough."""
    found, count = [], _TOGETHER
    for unit in reader.units():
        if count >= _TOGETHER:
            found.append(())
            count = 0
        found[-1] += (unit,)
        count += reader.rows(unit)
    return found


def _around(finder, pixels, names):
    """Some columns of the rows of a catalog near places in some pixels, and the part of each reader."""
    found = list(finder.of(pixels)) if len(pixels) else []
    readers = _all(lambda one: one[0]._reader(one[1]), found)
    rows = _Rows([(reader, unit) for reader in readers for unit in reader.units()], names)
    return rows, {id(reader): part.key() for reader, (_, part) in zip(readers, found)}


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

    def units(self):
        return _together(self._left)

    def rows(self, unit):
        """How many rows the first catalog has for a unit. Nobody knows the number of pairs yet."""
        return sum(self._left.rows(one) for one in unit)

    def size(self, unit, names):
        mine = None if names is None else self._split(names)[0]
        return sum(self._left.size(one, mine) for one in unit)

    @cached_property
    def schema(self):
        name = self._pairs.name
        others = [field.with_name(f"{name}.{field.name}") for field in self._pairs.right.schema]
        if self._pairs.match.has_distance:
            others.append(pa.field(f"{name}.{_DISTANCE}", pa.float64()))
        if self._pairs.lists:
            others = [pa.field(field.name, pa.large_list(field.type)) for field in others]
        made = pa.schema([*self._left.schema, *others])
        if twice := [one for one, times in Counter(made.names).items() if times > 1]:
            raise ValueError(f"there would be two columns called {', '.join(twice)}. Rename one of them before")
        return made

    def _split(self, names):
        """The names of columns for each of the two catalogs, without the name of the second one, and whether somebody
        wants the distance."""
        start = f"{self._pairs.name}."
        if names is None:
            return list(self._left.schema.names), list(self._pairs.right.schema.names), self._pairs.match.has_distance
        # A column of the first catalog can have a dot in its name too.
        left = set(self._left.schema.names)
        others = [name for name in names if name.startswith(start) and name not in left]
        mine = [name for name in names if not name.startswith(start) or name in left]
        others = [name.removeprefix(start) for name in others]
        if not self._pairs.match.has_distance:
            return mine, others, False
        return mine, [name for name in others if name != _DISTANCE], _DISTANCE in others

    def find(self, unit):
        pairs = self._pairs
        mine, others = pairs.match.names(pairs.left._sky, pairs.right._sky)
        pixel = pairs.left._sky.finest(self._left.schema.names)
        mine = list(dict.fromkeys(mine + pixel))
        rows = _Rows([(self._left, one) for one in unit], mine)
        here = rows.keys(mine, self._left.nothing)
        pixels = pairs.left._sky.pixels(here)
        near = np.flatnonzero(_sky.within(pairs._near.all, pixels))
        other, _ = _around(pairs._around, pixels[near], others)
        if other.count:
            here = here if len(near) == rows.count else here.take(pa.array(near))
            left, right, arcsec = pairs.match.pairs(pairs.left._sky, pairs.right._sky, here, other.keys(others, None))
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
        table = wanted(table.append_column(_ROW, pa.array(np.arange(table.num_rows))), pairs._where)
        return self._some(found, table[_ROW].to_numpy())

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

    def numbers(self, unit, found):
        raise TypeError("rows of pairs have no numbers. Write them as a catalog first")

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
        check(others, self._pairs.right.schema)
        table = found.mine.table(mine, found.left, self._left.nothing) if mine else None
        columns = dict(zip(table.column_names, table.columns)) if mine else {}
        if others:
            table = found.others.table(
                others, found.right, lambda names: shape(self._pairs.right.schema, names).empty_table()
            )
            for name, column in zip(table.column_names, table.columns):
                columns[f"{self._pairs.name}.{name}"] = self._listed(column, found)
        if with_distance:
            distance = pa.array(found.arcsec, mask=np.isnan(found.arcsec))
            columns[f"{self._pairs.name}.{_DISTANCE}"] = self._listed(distance, found)
        # In the order in which somebody asked for them, where parts of a column come with the first one.
        order = dict.fromkeys(split(name, columns)[0] for name in names)
        return pa.table({name: columns[name] for name in order})

    def _listed(self, column, found):
        if found.offsets is None:
            return column
        if isinstance(column, pa.ChunkedArray):
            column = column.combine_chunks() if column.num_chunks != 1 else column.chunk(0)
            if isinstance(column, pa.ChunkedArray):
                column = pa.array([], column.type) if not column.num_chunks else pa.concat_arrays(column.chunks)
        return pa.LargeListArray.from_arrays(pa.array(found.offsets), column)


class _AloneReader:
    """The rows of one part of the second catalog that are in no pair, with what `Reader` can do."""

    def __init__(self, alone, part):
        self._pairs, self._near, self._finder = alone.pairs, alone._near, alone._around
        self._key, self._wanted = part.key(), alone.wanted._reader(part)

    @property
    def schema(self):
        return self._wanted.schema

    def units(self):
        return _together(self._wanted)

    def rows(self, unit):
        return sum(self._wanted.rows(one) for one in unit)

    def size(self, unit, names):
        return sum(self._wanted.size(one, names) for one in unit)

    def nothing(self, names):
        return self._wanted.nothing(names)

    def find(self, unit):
        pairs = self._pairs
        skies = pairs.left._sky, pairs.right._sky
        theirs, mine = pairs.match.names(*skies)
        mine = list(dict.fromkeys(mine + skies[1].finest(self.schema.names)))
        rows = _Rows([(self._wanted, one) for one in unit], mine)
        pixels = skies[1].pixels(rows.keys(mine, self._wanted.nothing))
        # The rows of the first catalog around these, and then all of the second one that these can have as neighbours.
        theirs = list(dict.fromkeys(theirs + skies[0].finest(pairs.left.schema.names)))
        first, _ = _around(self._finder, pixels[_sky.within(self._near.all, pixels)], theirs)
        if not first.count:
            return rows, np.arange(rows.count)
        first = first.keys(theirs, None)
        others, parts = _around(pairs._around, skies[0].pixels(first), mine)
        if not others.count:
            return rows, np.arange(rows.count)
        _, right, _ = pairs.match.pairs(*skies, first, others.keys(mine, None))
        used = {}
        for reader, one, numbers in others.numbers(np.unique(right)):
            if parts[id(reader)] == self._key:
                used.setdefault(one, []).append(numbers)
        is_alone = np.ones(rows.count, bool)
        start = 0
        for _, one, numbers in rows.numbers(np.arange(rows.count)):
            if one in used:
                is_alone[start : start + len(numbers)] = ~np.isin(numbers, np.concatenate(used[one]))
            start += len(numbers)
        return rows, np.flatnonzero(is_alone)

    def count(self, unit, found):
        return len(found[1])

    def numbers(self, unit, found):
        raise TypeError("rows without a partner have no numbers. Write them as a catalog first")

    def take(self, unit, found, names=None, some=None):
        names = self.schema.names if names is None else list(dict.fromkeys(names))
        check(names, self.schema)
        rows, alone = found
        return rows.table(names, alone if some is None else alone[some], self._wanted.nothing)

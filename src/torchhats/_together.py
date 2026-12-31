"""Several catalogs as one, with their rows behind each other, and columns under other names."""

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from ._catalog import Catalog, both
from ._read import PIXEL, Part, has, names_in, shape, split, wanted

_ROW = "__row"


def concat(catalogs):
    """The rows of several catalogs as one, for example of two surveys, or of the parts of one.

    Rows lack the values of columns that only other catalogs have. Types become one that has all of the values, such as
    float64 for float32 and float64. The columns with the places need the same names in all of them, and
    `Catalog.rename` can give them that. Without `shuffle`, the rows of the first catalog come first.
    """
    catalogs = list(catalogs)
    if not catalogs:
        raise ValueError("there are no catalogs")
    first = catalogs[0]
    for one in catalogs[1:]:
        if (one._sky.ra, one._sky.dec) != (first._sky.ra, first._sky.dec):
            raise ValueError(
                f"the places are in {first._sky.ra} and {first._sky.dec} of one catalog, and in {one._sky.ra} and "
                f"{one._sky.dec} of another one. Catalog.rename gives them the same names"
            )
    properties = {"obs_collection": " + ".join(dict.fromkeys(one._called() for one in catalogs))}
    return Together([member(one, _same) for one in catalogs], properties | places(first._sky.ra, first._sky.dec))


def renamed(catalog, names):
    """The catalog with other names for some columns, a dict from the old to the new ones."""
    properties = dict(catalog.properties)
    for key in ("hats_col_ra", "hats_col_dec", "hats_col_healpix"):
        if key in properties:
            properties[key] = names.get(properties[key], properties[key])
    return Together([member(catalog, partial(_other, names))], properties)


def places(ra, dec):
    """What the properties of a catalog say about its columns with places."""
    return {} if ra is None or dec is None else {"hats_col_ra": ra, "hats_col_dec": dec, "hats_col_healpix": PIXEL}


def _same(names):
    return {name: name for name in names}


def _other(new, names):
    missing = [name for name in new if name not in names]
    if missing:
        raise KeyError(f"there is no column {missing[0]}, but {', '.join(names)}")
    made = {new.get(name, name): name for name in names}
    if len(made) < len(names):
        raise ValueError("two columns would have the same name")
    return made


class _Member(NamedTuple):
    """One of the catalogs."""

    catalog: Catalog
    naming: Callable  # makes a dict from the new names to the old ones, of the old ones
    late: pc.Expression | None  # which rows are wanted, if that needs columns that only the whole has
    known: list  # its schema, once somebody needs it

    @property
    def schema(self):
        if not self.known:
            self.known.append(self.catalog.schema)
        return self.known[0]

    @property
    def names(self):
        return self.naming(self.schema.names)


def member(catalog, naming):
    return _Member(catalog, naming, None, [])


class _Of(Part):
    """A part of one of the catalogs."""

    __slots__ = ("member", "part")

    def __init__(self, member, part):
        super().__init__(part.place, part.order, part.pixel, part.is_folder, part.is_margin)
        self.member, self.part = member, part

    def cells(self):
        return self.part.cells()

    def key(self):
        return self.member, self.part.key()


class Together(Catalog):
    """Rows of several catalogs. It can do what any catalog can."""

    def __init__(self, members, properties):
        first = members[0].catalog
        files = [one.catalog._files for one in members]
        is_far = [not isinstance(one, fsspec.implementations.local.LocalFileSystem) for one in files]
        parts = [_Of(i, part) for i, one in enumerate(members) for part in one.catalog.parts]
        super().__init__(files[is_far.index(True) if any(is_far) else 0], parts, properties)
        self._library, self._device = first._library, first._device
        self._members = members

    @property
    def schema(self):
        if not self._types:
            kinds = {}
            for one in self._members:
                for new, old in one.names.items():
                    kind = one.schema.field(old).type
                    kinds[new] = _common(new, kinds[new], kind) if new in kinds else kind
            self._types.append(pa.schema(list(kinds.items())))
        return self._types[0]

    def _reader(self, part):
        return self._opened(part.member, self._members[part.member].catalog._reader(part.part))

    def _opened(self, i, reader):
        return _Reader(reader, self._members[i], self.schema, self._sky)

    def _each(self, change):
        """The same change for each of the catalogs, with the parts that are left of it."""
        members = []
        for i, one in enumerate(self._members):
            left = [part.part for part in self.parts if part.member == i]
            members.append(one._replace(catalog=change(one, one.catalog._only(left))))
        parts = [_Of(i, part) for i, one in enumerate(members) for part in one.catalog.parts]
        return self._with(_members=members, parts=parts)

    def search(self, region):
        return self._each(lambda one, catalog: catalog.search(region))

    def _within(self, ranges):
        members = [one._replace(catalog=one.catalog._within(ranges)) for one in self._members]
        return self._with(_members=members)

    def find(self, column, values):
        return self._each(lambda one, catalog: catalog.find(one.names.get(column, column), values))

    def where(self, expression):
        members = []
        for one in self._members:
            names, schema = one.names, self.schema
            is_known = all(
                names.get(name) == name and one.schema.field(name).type == schema.field(name).type
                for name in names_in(expression, schema.names)
            )
            if is_known:
                members.append(one._replace(catalog=one.catalog.where(expression)))
            else:
                members.append(one._replace(late=expression if one.late is None else one.late & expression))
        return self._with(_members=members)

    @property
    def margin(self):
        """That of the catalog, if there is only one. That of several would have different edges."""
        margin = self._members[0].catalog.margin if len(self._members) == 1 else None
        if margin is None:
            return None
        properties = margin.properties | {
            key: self.properties[key]
            for key in margin.properties
            if key.startswith("hats_col") and key in self.properties
        }
        return Together([self._members[0]._replace(catalog=margin, known=[])], properties)

    def count(self):
        if self._is_whole and all(one.late is None for one in self._members):
            return sum(one.catalog.count() for one in self._members)
        return super().count()

    def statistics(self, columns=None):
        found, mine = {}, dict.fromkeys(self.schema.names)
        for i, one in enumerate(self._members):
            names = one.names
            wanted = [split(name, mine) for name in (mine if columns is None else columns)]
            wanted = {".".join([names[top], *steps]): ".".join([top, *steps]) for top, steps in wanted if top in names}
            left = one.catalog._only([part.part for part in self.parts if part.member == i])
            for path, known in left.statistics(list(wanted)).items():
                old, steps = split(path, wanted)
                new = ".".join([wanted[old], *steps])
                found[new] = both(found[new], known) if new in found else known
        return found


class _Reader:
    """An open part, with the names and types of the whole. It can do what `_read.Reader` can."""

    def __init__(self, reader, one, schema, sky):
        self._reader, self._names, self._late = reader, one.names, one.late
        self.schema = schema
        # Without the column with pixels, they are calculated if another catalog has them.
        self._pixel, self._their = sky.pixel, one.catalog._sky

    def units(self):
        return self._reader.units()

    def rows(self, unit):
        return self._reader.rows(unit)

    def size(self, unit, names):
        return self._reader.size(unit, self._theirs(self.schema.names if names is None else names))

    def nothing(self, names):
        return shape(self.schema, names).empty_table()

    def numbers(self, unit, found):
        numbers = self._reader.numbers(unit, found[0])
        return numbers if found[1] is None else numbers[found[1]]

    def find(self, unit):
        found = self._reader.find(unit)
        if self._late is None:
            return found, None
        table = self.take(unit, (found, None), names_in(self._late, self.schema.names))
        table = wanted(table.append_column(_ROW, pa.array(np.arange(table.num_rows))), self._late)
        return found, table[_ROW].to_numpy()

    def count(self, unit, found):
        return self._reader.count(unit, found[0]) if found[1] is None else len(found[1])

    def take(self, unit, found, names=None, some=None):
        found, rows = found
        if some is not None:
            rows = some if rows is None else rows[some]
        made = shape(self.schema, names)
        theirs = self._theirs(self.schema.names if names is None else names)
        makes_pixels = self._pixel in made.names and self._pixel not in self._names
        more = self._their.columns() if makes_pixels else []
        table = self._reader.take(unit, found, [*theirs, *more], rows) if theirs or more else None
        count = self._reader.count(unit, found) if rows is None else len(rows)
        columns, read = [], () if table is None else set(table.column_names)
        for field in made:
            old = self._names.get(field.name)
            if old in read:
                chunks = [_shaped(chunk, field.type) for chunk in table[old].chunks]
                columns.append(pa.chunked_array(chunks, field.type))
            elif makes_pixels and field.name == self._pixel:
                columns.append(pa.array(self._their.pixels(table), field.type))
            else:
                columns.append(pa.nulls(count, field.type))
        return pa.table(columns, schema=made)

    def _theirs(self, names):
        """Those of the names that this catalog has, as it calls them."""
        found, known = [], dict.fromkeys(self.schema.names)
        for name in names:
            top, steps = split(name, known)
            old = self._names.get(top)
            if old is not None and has(self._reader.schema.field(old).type, steps):
                found.append(".".join([old, *steps]))
        return list(dict.fromkeys(found))


def _is_list(kind):
    return pa.types.is_list(kind) or pa.types.is_large_list(kind)


def _common(name, one, other):
    """A type for the values of two."""
    if one == other:
        return one
    if pa.types.is_struct(one) and pa.types.is_struct(other):
        fields = {field.name: field.type for field in one}
        for field in other:
            known = fields.get(field.name)
            fields[field.name] = field.type if known is None else _common(f"{name}.{field.name}", known, field.type)
        return pa.struct(list(fields.items()))
    if _is_list(one) and _is_list(other):
        made = pa.list_ if pa.types.is_list(one) and pa.types.is_list(other) else pa.large_list
        return made(_common(name, one.value_type, other.value_type))
    try:
        fields = [pa.schema([(name, kind)]) for kind in (one, other)]
        return pa.unify_schemas(fields, promote_options="permissive").field(0).type
    except pa.ArrowException as error:
        raise TypeError(
            f"{name} has the type {one} in one catalog and {other} in another one. Catalog.rename can keep them apart"
        ) from error


def _shaped(array, kind):
    """An array with a type that can have more parts, or larger numbers. An error if numbers would change."""
    if array.type == kind:
        return array
    mask = array.is_null() if array.null_count else None
    if pa.types.is_struct(kind) and pa.types.is_struct(array.type):
        known = {field.name: array.field(i) for i, field in enumerate(array.type)}
        lists = next((column for column in known.values() if _is_list(column.type)), None)
        fields = []
        for field in kind:
            if field.name in known:
                fields.append(_shaped(known[field.name], field.type))
            elif lists is not None and _is_list(field.type):
                # A part of a light curve that only others have, with as many entries as the rest.
                counts = pc.fill_null(pc.list_value_length(lists), 0).to_numpy()
                made = pa.LargeListArray if pa.types.is_large_list(field.type) else pa.ListArray
                offsets = np.append(0, np.cumsum(counts))
                offsets = pa.array(offsets, pa.int64() if made is pa.LargeListArray else pa.int32())
                fields.append(made.from_arrays(offsets, pa.nulls(int(counts.sum()), field.type.value_type)))
            else:
                fields.append(pa.nulls(len(array), field.type))
        return pa.StructArray.from_arrays(fields, fields=list(kind), mask=mask)
    if _is_list(kind) and _is_list(array.type) and pa.types.is_struct(kind.value_type):
        made = pa.LargeListArray if pa.types.is_large_list(kind) else pa.ListArray
        offsets = array.offsets.cast(pa.int64() if made is pa.LargeListArray else pa.int32())
        first, last = offsets[0].as_py(), offsets[-1].as_py()
        values = _shaped(array.values.slice(first, last - first), kind.value_type)
        return made.from_arrays(pc.subtract(offsets, offsets[0]), values, type=kind, mask=mask)
    return array.cast(kind)

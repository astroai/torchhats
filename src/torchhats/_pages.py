"""Single pages of a column of Parquet.

pyarrow reads a column of a group of rows as a whole, and that can be gigabytes. Files can have an index that says where
each page of a column is and which rows it has. This finds the pages with the rows that somebody wants, and writes a
small file of Parquet around them, which pyarrow then reads as any other. The pages themselves stay as they are.
"""

from base64 import b64encode
from itertools import groupby
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# The types of Thrift's compact protocol, in which Parquet has everything but its pages.
_TRUE, _FALSE, _BYTE, _I16, _I32, _I64, _DOUBLE, _BINARY, _LIST, _SET, _MAP, _STRUCT = range(1, 13)
_DEEPEST = 32


class _Walk:
    """Reads what Thrift wrote. A struct is a dict from the number of a field to its type and value, and a list is the
    type of its entries and a list of them."""

    def __init__(self, data):
        self.data = data
        self.at = 0

    def number(self):
        data, at = self.data, self.at
        byte = data[at]
        at += 1
        made, shift = byte & 0x7F, 7
        while byte > 0x7F:
            if shift > 63:
                raise ValueError("a number is too long")
            byte = data[at]
            at += 1
            made |= (byte & 0x7F) << shift
            shift += 7
        self.at = at
        return made

    def signed(self):
        made = self.number()
        return made >> 1 ^ -(made & 1)

    def fields(self):
        """The number and the type of each field of a struct. Whoever asks reads the value before the next one."""
        last = 0
        while byte := self.data[self.at]:
            self.at += 1
            last = last + (byte >> 4) if byte > 0x0F else self.signed()
            yield last, byte & 15
        self.at += 1

    def size(self):
        """The type of the entries of a list, and how many there are."""
        byte = self.data[self.at]
        self.at += 1
        return byte & 15, self.number() if byte >= 0xF0 else byte >> 4

    def bytes(self, count):
        start, self.at = self.at, self.at + count
        if self.at > len(self.data):
            raise ValueError("a text goes beyond the end")
        return self.data[start : self.at]

    def value(self, kind, depth=0):
        if _I16 <= kind <= _I64:
            return self.signed()
        if kind == _BINARY:
            return self.bytes(self.number())
        if depth > _DEEPEST:
            raise ValueError("there are too many levels")
        if kind == _STRUCT:
            return {field: (inner, self.value(inner, depth + 1)) for field, inner in self.fields()}
        if kind in (_LIST, _SET):
            inner, count = self.size()
            if inner in (_TRUE, _FALSE, _BYTE):
                return inner, list(self.bytes(count))
            return inner, [self.value(inner, depth + 1) for _ in range(count)]
        if kind in (_TRUE, _FALSE):
            return kind
        if kind == _BYTE:
            return self.bytes(1)
        if kind == _DOUBLE:
            return self.bytes(8)
        raise ValueError(f"there is something of the type {kind}")


def _number(made):
    out = bytearray()
    while made > 0x7F:
        out.append(made & 0x7F | 0x80)
        made >>= 7
    out.append(made)
    return bytes(out)


def _signed(value):
    return _number(value << 1 if value >= 0 else (-value << 1) - 1)


def _field(field, kind, data):
    # Thrift can also write the distance to the last field, which is shorter.
    return bytes([kind]) + _signed(field) + data


def _list(kind, entries):
    return (
        bytes([len(entries) << 4 | kind]) if len(entries) < 15 else bytes([0xF0 | kind]) + _number(len(entries))
    ) + (b"".join(entries))


def _written(kind, value):
    """What Thrift writes for a value as `_Walk` has it."""
    if _I16 <= kind <= _I64:
        return _signed(value)
    if kind == _BINARY:
        return _number(len(value)) + bytes(value)
    if kind == _STRUCT:
        return b"".join(_field(field, inner, _written(inner, one)) for field, (inner, one) in value.items()) + b"\0"
    if kind in (_LIST, _SET):
        inner, entries = value
        return _list(inner, [_written(inner, one) for one in entries])
    if kind in (_TRUE, _FALSE):
        return b""
    return bytes(value)


# The numbers of the fields that matter here, as parquet.thrift has them.
_VERSION, _SCHEMA, _ROWS, _GROUPS, _PAIRS = 1, 2, 3, 4, 5
_ABOUT, _WHERE_PAGES, _SIZE_PAGES, _WHERE_VALUES, _SIZE_VALUES = 3, 4, 5, 6, 7
_SIZE, _FIRST_PAGE, _DICTIONARY = 7, 9, 11
_CHILDREN, _ARROW = 5, b"ARROW:schema"
# type, encodings, path_in_schema, codec, num_values and the size when unpacked, which are true or too large for less pages
_KEPT = (1, 2, 3, 4, 5, 6)


class _Top(NamedTuple):
    """A column of a table, which can have several columns of numbers."""

    first: int
    count: int
    schema: bytes
    pairs: bytes


class Pages:
    """The pages of an open file.

    metadata: what pyarrow knows about it.
    footer: the bytes of its footer, without the eight at the end.
    source: reads bytes, see `_files`.
    """

    def __init__(self, metadata, footer, source):
        self._metadata = metadata
        self._source = source
        self._places = {}
        walk = _Walk(footer)
        self._version = self._schema = b""
        self._groups, self._tops = [], None
        for field, kind in walk.fields():
            at = walk.at
            if field == _GROUPS:
                self._groups = [self._columns(walk) for _ in range(walk.size()[1])]
                continue
            walk.value(kind)
            if field == _VERSION:
                self._version = _field(field, kind, bytes(footer[at : walk.at]))
            elif field == _SCHEMA:
                self._schema = footer[at : walk.at]
        ends = [
            column[where][1] + column[size][1]
            for columns in self._groups
            for column in columns
            for where, size in ((_WHERE_PAGES, _SIZE_PAGES), (_WHERE_VALUES, _SIZE_VALUES))
            if where in column and size in column
        ]
        if ends:
            # The indexes are the last thing before the footer in all files that somebody has seen. `_index` checks it.
            source.guess(max(ends) + len(footer) + 8)

    @staticmethod
    def _columns(walk):
        columns = []
        for field, kind in walk.fields():
            value = walk.value(kind)
            if field == 1:
                columns = value[1]
        return columns

    def _index(self, group, columns):
        """Where the pages of some columns are: their offsets, sizes and first rows."""
        missing = [column for column in columns if (group, column) not in self._places]
        for is_last in (False, True):
            chunks = [self._groups[group][column] for column in missing]
            data = self._source.read(
                [(chunk[_WHERE_PAGES][1], chunk[_WHERE_PAGES][1] + chunk[_SIZE_PAGES][1]) for chunk in chunks]
            )
            try:
                for column, chunk, one in zip(missing, chunks, data):
                    self._places[group, column] = self._locations(group, chunk, one)
                break
            except (IndexError, KeyError, ValueError):
                if is_last:
                    raise ValueError("the index of pages is damaged") from None
                self._source.guess(None)
        return [self._places[group, column] for column in columns]

    def _locations(self, group, chunk, data):
        found = _Walk(data).value(_STRUCT)[1][1][1]
        places = np.array([(page[1][1], page[2][1], page[3][1]) for page in found], np.int64).reshape(-1, 3)
        start, stop = _extent(chunk[_ABOUT][1])
        offsets, sizes, firsts = places.T
        rows = self._metadata.row_group(group).num_rows
        is_right = len(places) and firsts[0] == 0 and firsts[-1] < max(rows, 1) and (np.diff(firsts) >= 0).all()
        if not (is_right and start <= offsets[0] and (np.diff(offsets) >= sizes[:-1]).all() and (sizes > 0).all()):
            raise ValueError("the pages are not in order")
        if offsets[-1] + sizes[-1] > stop:
            raise ValueError("the pages go beyond their column")
        return offsets, sizes, np.append(firsts, rows)

    def rows_between(self, group, column, ranges):
        """The rows of the pages that can have whole numbers in one of the sorted `ranges` (n, 2)."""
        ((_, _, firsts),) = self._index(group, [column])
        chunk = self._groups[group][column]
        start = chunk[_WHERE_VALUES][1]
        (data,) = self._source.read([(start, start + chunk[_SIZE_VALUES][1])])
        found = _Walk(data).value(_STRUCT)
        least, most = (np.frombuffer(b"".join(found[field][1][1]), "<i8") for field in (2, 3))
        if not len(least) == len(most) == len(firsts) - 1:
            raise ValueError("the index of values is damaged")
        # The first range that ends behind the least number has to begin before the largest one.
        at = np.searchsorted(ranges[:, 1], least, "right")
        wanted = at < len(ranges)
        wanted[wanted] = ranges[at[wanted], 0] <= most[wanted]
        return _spread(firsts[:-1][wanted], firsts[1:][wanted])

    def read(self, group, columns, rows):
        """The sorted `rows` of a group, as a table of Arrow for each of the `columns`, which are numbers of leaves."""
        wanted, ranges = [], []
        for column, (offsets, sizes, firsts) in zip(columns, self._index(group, columns)):
            pages = np.unique(np.searchsorted(firsts, rows, "right") - 1)
            start, _ = _extent(self._groups[group][column][_ABOUT][1])
            wanted.append((column, firsts, pages, len(ranges)))
            # Before the first page there can be a dictionary, which all of them need.
            ranges.append((start, int(offsets[0])))
            ranges += [(int(offsets[page]), int(offsets[page] + sizes[page])) for page in pages]
        data = self._source.read(ranges)
        tables = []
        # Each column of the table gets a file, because a group of rows says something about all numbers of its file, and
        # some catalogs have thousands of columns.
        for top, some in groupby(wanted, lambda one: self._top(one[0])):
            some = list(some)
            chunks = []
            for column, firsts, pages, at in some:
                pieces = data[at : at + 1 + len(pages)]
                about = self._groups[group][column][_ABOUT][1]
                chunks.append((column - top.first, about, pieces, int(np.diff(firsts)[pages].sum())))
            made = pq.ParquetFile(pa.BufferReader(self._around(top, chunks)))
            for i, (column, firsts, pages, _) in enumerate(some):
                path = made.metadata.row_group(i).column(column - top.first).path_in_schema
                table = made.read_row_group(i, columns=[path], use_threads=False)
                # The number of a row among those of the pages that were read.
                before = np.append(0, np.cumsum(np.diff(firsts)[pages]))
                page = np.searchsorted(firsts[pages], rows, "right") - 1
                tables.append(table.take(pa.array(before[page] + rows - firsts[pages][page])))
        return tables

    def _top(self, column):
        """The column of the table that has a column of numbers."""
        if self._tops is None:
            self._tops = self._read_schema()
        return self._tops[column]

    def _read_schema(self):
        walk = _Walk(self._schema)
        elements = []
        for _ in range(walk.size()[1]):
            start = walk.at
            children = walk.value(_STRUCT).get(_CHILDREN, (_I32, 0))[1]
            elements.append((bytes(self._schema[start : walk.at]), children))
        head = _Walk(elements[0][0]).value(_STRUCT) | {_CHILDREN: (_I32, 1)}
        kinds = self._metadata.schema.to_arrow_schema()
        has_kinds = _ARROW in (self._metadata.metadata or {})
        tops, at = [], 1
        for field in kinds:
            start, count, missing = at, 0, 1
            while missing:
                children = elements[at][1]
                count += not children
                missing += children - 1
                at += 1
            schema = _list(_STRUCT, [_written(_STRUCT, head), *(one for one, _ in elements[start:at])])
            pairs = b""
            if has_kinds:
                # What pyarrow has written there about the types, for this column alone.
                pair = {1: (_BINARY, _ARROW), 2: (_BINARY, b64encode(pa.schema([field]).serialize()))}
                pairs = _field(_PAIRS, _LIST, _list(_STRUCT, [_written(_STRUCT, pair)]))
            tops += [_Top(len(tops), count, _field(_SCHEMA, _LIST, schema), pairs)] * count
        return tops

    def _around(self, top, chunks):
        """A small file with a group of rows for each chunk of a column, which has nothing for the other columns."""
        body, place, groups = [b"PAR1"], 4, []
        for column, about, pieces, rows in chunks:
            size = sum(map(len, pieces))
            new = {field: about[field] for field in _KEPT} | {_SIZE: (_I64, size)}
            if _DICTIONARY in about and len(pieces[0]):
                new |= {_FIRST_PAGE: (_I64, place + len(pieces[0])), _DICTIONARY: (_I64, place)}
            else:
                new[_FIRST_PAGE] = _I64, place
            columns = [_written(_STRUCT, {2: (_I64, 0)})] * top.count
            columns[column] = _written(_STRUCT, {2: (_I64, 0), _ABOUT: (_STRUCT, new)})
            rest = _written(_STRUCT, {2: (_I64, size), 3: (_I64, rows)})
            groups.append(_field(1, _LIST, _list(_STRUCT, columns)) + rest)
            body += pieces
            place += size
        rows = sum(chunk[3] for chunk in chunks)
        footer = self._version + top.schema + _field(_ROWS, _I64, _signed(rows))
        footer += _field(_GROUPS, _LIST, _list(_STRUCT, groups)) + top.pairs + b"\0"
        return b"".join([*body, footer, len(footer).to_bytes(4, "little"), b"PAR1"])


def _extent(about):
    """Where the bytes of a column begin and end."""
    start = about[_FIRST_PAGE][1]
    if _DICTIONARY in about and 0 < about[_DICTIONARY][1] < start:
        start = about[_DICTIONARY][1]
    return start, start + about[_SIZE][1]


def _spread(starts, stops):
    """All numbers from each start to its stop, one range after another."""
    counts = stops - starts
    ends = np.cumsum(counts)
    return np.arange(ends[-1] if len(ends) else 0) + np.repeat(starts - ends + counts, counts)


def joins(kind):
    """Whether `joined_tables` can put parts of a column of this type together."""
    if pa.types.is_struct(kind):
        return all(joins(field.type) for field in kind)
    if pa.types.is_list(kind) or pa.types.is_large_list(kind):
        return joins(kind.value_type)
    # Maps are not, and lists of a fixed size only if they have one number at each place.
    return not pa.types.is_nested(kind) or pa.types.is_fixed_size_list(kind) and not pa.types.is_nested(kind.value_type)


def joined_tables(tables):
    """One table from several with the same rows, which can have different parts of the same column."""
    columns = {}
    for table in tables:
        for name, column in zip(table.column_names, table.columns):
            columns.setdefault(name, []).append(column.combine_chunks())
    return pa.table({name: _merged(parts) for name, parts in columns.items()})


def _merged(parts):
    first = parts[0]
    if isinstance(first, pa.ChunkedArray):
        parts = [pa.concat_arrays(part.chunks) if part.num_chunks else pa.array([], part.type) for part in parts]
        first = parts[0]
    if len(parts) == 1:
        return first
    mask = first.is_null() if first.null_count else None
    if pa.types.is_struct(first.type):
        fields = {}
        for part in parts:
            for i, field in enumerate(part.type):
                fields.setdefault(field.name, []).append(part.field(i))
        return pa.StructArray.from_arrays([_merged(some) for some in fields.values()], list(fields), mask=mask)
    if pa.types.is_list(first.type) or pa.types.is_large_list(first.type):
        made = pa.ListArray if pa.types.is_list(first.type) else pa.LargeListArray
        return made.from_arrays(first.offsets, _merged([part.values for part in parts]), mask=mask)
    raise TypeError(f"parts of {first.type} cannot be put together")

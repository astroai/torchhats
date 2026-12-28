"""Columns of Arrow as tensors."""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch


class Ragged:
    """Lists of different lengths, such as light curves. List `i` has the entries of `values` from `offsets[i]` to
    `offsets[i + 1]`.

    `values` is a tensor, or a dict of tensors if each entry has several numbers.
    """

    __slots__ = ("offsets", "values")

    def __init__(self, values, offsets):
        self.values = values
        self.offsets = offsets

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        """One list, or several that follow each other."""
        if isinstance(i, slice):
            start, stop, step = i.indices(len(self))
            if step != 1:
                raise IndexError("only lists that follow each other can be taken out")
            offsets = self.offsets[start : max(start, stop) + 1]
            return Ragged(_each(self.values, lambda values: values[offsets[0] : offsets[-1]]), offsets - offsets[0])
        if not -len(self) <= i < len(self):
            raise IndexError(f"list {i} of {len(self)}")
        i %= len(self)
        return _each(self.values, lambda values: values[self.offsets[i] : self.offsets[i + 1]])

    @property
    def lengths(self):
        return self.offsets.diff()

    def padded(self, length=None, fill=0):
        """A tensor `(lists, length)`, with `fill` behind the short lists, and one that is True where there are entries.

        Without `length` it is the longest one. Of longer lists, only the first entries are there.
        """
        lengths = self.lengths
        if length is None:
            length = int(lengths.max()) if len(lengths) else 0
        steps = torch.arange(length, device=lengths.device)
        is_there = steps < lengths[:, None]
        places = (self.offsets[:-1, None] + steps)[is_there]

        def spread(values):
            made = values.new_full((len(lengths), length), fill)
            made[is_there] = values[places]
            return made

        return _each(self.values, spread), is_there

    def to_nested(self):
        """The lists as nested tensors of PyTorch, without a copy."""
        return _each(self.values, lambda values: torch.nested.nested_tensor_from_jagged(values, self.offsets))

    def to(self, *device, **how):
        return Ragged(_each(self.values, lambda values: values.to(*device, **how)), self.offsets.to(*device, **how))

    def pin_memory(self):
        return Ragged(_each(self.values, torch.Tensor.pin_memory), self.offsets.pin_memory())

    def __repr__(self):
        shown = {name: str(values.dtype) for name, values in self.values.items()} if self._has_names() else self.values
        return f"Ragged({len(self)} lists, values={shown})"

    def _has_names(self):
        return isinstance(self.values, dict)


def _each(values, change):
    if isinstance(values, dict):
        return {name: _each(value, change) for name, value in values.items()}
    if isinstance(values, list):
        raise TypeError("lists of texts have no tensors")
    return change(values)


class Batch(dict):
    """Rows of a catalog: a tensor for each column, a `Ragged` for lists, or a list of `str` for texts.

    Where a column lacks values, its numbers are NaN, or what `fill` said, and `valid(name)` is False.
    """

    def __init__(self, columns=(), valid=()):
        super().__init__(columns)
        self._valid = dict(valid)

    @property
    def rows(self):
        return len(next(iter(self.values()), ()))

    def valid(self, name):
        """Truth values that say which rows of a column have a number in the file."""
        if name in self._valid:
            return self._valid[name]
        column = self[name]
        if not isinstance(column, torch.Tensor):
            raise TypeError(f"{name} has no single numbers")
        return torch.ones_like(column, dtype=torch.bool)

    def _change(self, change):
        return Batch(
            {name: change(column) for name, column in self.items()},
            {name: change(column) for name, column in self._valid.items()},
        )

    def __reduce__(self):
        return Batch, (dict(self), self._valid)

    def to(self, *device, **how):
        """The same on another device. Texts stay where they are."""
        return self._change(lambda column: column if isinstance(column, list) else column.to(*device, **how))

    def pin_memory(self):
        return self._change(lambda column: column if isinstance(column, list) else column.pin_memory())


def batch_of(table, fill=None):
    """All columns of a table of Arrow."""
    fill = fill or {}
    valid = {}
    columns = {name: _column(column, name, fill, valid) for name, column in zip(table.column_names, table.columns)}
    return Batch(columns, valid)


def _whole(column):
    """One array without gaps between chunks."""
    if isinstance(column, pa.ChunkedArray):
        column = (
            column.chunk(0)
            if column.num_chunks == 1
            else pa.concat_arrays(column.chunks or [pa.array([], column.type)])
        )
    if pa.types.is_dictionary(column.type):
        return column.dictionary_decode()
    return column.storage if isinstance(column, pa.ExtensionArray) else column


def _is_list(kind):
    return pa.types.is_list(kind) or pa.types.is_large_list(kind)


def _is_text(kind):
    return pa.types.is_string(kind) or pa.types.is_large_string(kind) or pa.types.is_string_view(kind)


def _column(column, name, fill, valid):
    array = _whole(column)
    kind = array.type
    if _is_text(kind) or pa.types.is_binary(kind) or pa.types.is_large_binary(kind):
        return array.to_pylist()
    if _is_list(kind):
        return _lists(array, name, fill)
    if pa.types.is_fixed_size_list(kind):
        if array.null_count:
            raise TypeError(f"column {name} lacks some of its lists")
        inner = {}
        values = _column(array.flatten(), name, fill, inner)
        if inner:
            valid[name] = inner[name].view(len(array), kind.list_size)
        return values.view(len(array), kind.list_size, *values.shape[1:])
    if pa.types.is_struct(kind):
        return _struct(array, name, fill)
    values, is_there = _numbers(array, name, fill)
    if is_there is not None:
        valid[name] = is_there
    return values


def _numbers(array, name, fill):
    """A tensor, and where it has values if some are missing."""
    kind = array.type
    if pa.types.is_temporal(kind):
        # As many units since 1970 as the file has, such as microseconds.
        array = array.view(pa.int32() if kind.bit_width == 32 else pa.int64())
    elif not (pa.types.is_integer(kind) or pa.types.is_floating(kind) or pa.types.is_boolean(kind)):
        raise TypeError(f"column {name} has the type {kind}, for which there are no tensors. Leave it out of `columns`")
    is_there = None
    if array.null_count:
        is_there = torch.from_numpy(np.array(array.is_valid().to_numpy(zero_copy_only=False)))
        if name in fill:
            value = fill[name]
        elif pa.types.is_floating(array.type):
            value = np.nan
        else:
            raise ValueError(
                f"column {name} lacks some values, and {array.type} has no number for that. "
                f"Say what should be there with fill={{{name!r}: -1}}"
            )
        value = np.float16(value) if pa.types.is_float16(array.type) else value
        array = array.fill_null(pa.scalar(value, array.type))
    numbers = array.to_numpy(zero_copy_only=False)
    # The memory of Arrow can belong to somebody else, and nobody may write to it. Shuffled batches are copies anyway.
    return torch.from_numpy(numbers if numbers.flags.writeable else numbers.copy()), is_there


def _offsets(array, name):
    if array.null_count:
        # A list that is missing has no entries here, whatever the file has at its place.
        array = pc.fill_null(array, pa.scalar([], array.type))
    offsets = array.offsets.to_numpy().astype(np.int64)
    return array.values.slice(offsets[0], offsets[-1] - offsets[0]), torch.from_numpy(offsets - offsets[0])


def _lists(array, name, fill):
    values, offsets = _offsets(array, name)
    if pa.types.is_struct(values.type):
        parts = {
            field.name: _entries(values.field(i), f"{name}.{field.name}", fill) for i, field in enumerate(values.type)
        }
        return Ragged(parts, offsets)
    return Ragged(_entries(values, name, fill), offsets)


def _entries(array, name, fill):
    array = _whole(array)
    if _is_text(array.type):
        return array.to_pylist()
    return _numbers(array, name, fill)[0]


def _struct(array, name, fill):
    """Lists that belong together, such as the times and magnitudes of a light curve, or plain fields."""
    if array.null_count:
        raise TypeError(
            f"column {name} lacks some rows as a whole. Ask for its parts, such as {name}.{array.type[0].name}"
        )
    parts = {}
    offsets = None
    fields = [(field.name, _whole(array.field(i))) for i, field in enumerate(array.type)]
    if not all(_is_list(field.type) for _, field in fields):
        raise TypeError(
            f"column {name} has parts of several kinds. Ask for some of them, such as {name}.{fields[0][0]}"
        )
    for part, field in fields:
        lists = _lists(field, f"{name}.{part}", fill)
        if offsets is None:
            offsets = lists.offsets
        elif not torch.equal(offsets, lists.offsets):
            raise ValueError(f"the lists in {name} have different lengths")
        parts[part] = lists.values
    return Ragged(parts, offsets)

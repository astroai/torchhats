"""Columns of Arrow as tensors."""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch

from ._read import below

# From so many rows on, each column gets a thread.
_MANY = 1 << 15
# From so many bytes on, threads make the tensors of a table.
_LARGE = 1 << 24


class Ragged:
    """Lists of different lengths, such as light curves. List `i` has the entries of `values` from `offsets[i]` to
    `offsets[i + 1]`.

    `values` is a tensor, or a dict of tensors if each entry has several numbers. If the entries are lists too, such as
    the rows of images, it is a `Ragged`.
    """

    __slots__ = ("_device", "_given", "_library", "_offsets", "_values")

    def __init__(self, values, offsets, library="torch", device=None):
        # These are tensors for all libraries. Those of JAX are made of them once somebody needs them.
        self._values = values
        self._offsets = offsets
        self._library, self._device = library, device
        self._given = None

    @property
    def values(self):
        return self._both()[0]

    @property
    def offsets(self):
        return self._both()[1]

    def _both(self):
        if self._given is not None:
            return self._given
        offsets = self._offsets
        if self._library == "jax" and offsets[-1] < 1 << 31:
            # JAX often has 32 bits only, and that is enough here.
            offsets = offsets.int()
        found = _each(self._values, self._give, texts=True), self._give(offsets)
        if self._library == "jax":
            self._given = found
        return found

    def _give(self, tensor):
        if isinstance(tensor, Ragged):
            return tensor.in_library(self._library, self._device)
        return given(tensor, self._library, self._device)

    def _like(self, values, offsets):
        return Ragged(values, offsets, self._library, self._device)

    def in_library(self, library, device=None):
        """The same lists for "torch", "numpy" or "jax", on a device of it."""
        if library == "torch":
            made = self if device is None else self.to(device)
            return Ragged(_each(made._values, _texts, texts=True), made._offsets)
        made = Ragged(_each(self._values, _texts, texts=True), self._offsets, library, device)
        # Now, so that they are on their way to the device before somebody waits for them.
        made._both()
        return made

    def __len__(self):
        return len(self._offsets) - 1

    def __getitem__(self, i):
        """One list, or several that follow each other."""
        if isinstance(i, slice):
            start, stop, step = i.indices(len(self))
            if step != 1:
                raise IndexError("only lists that follow each other can be taken out. See `take`")
            offsets = self._offsets[start : max(start, stop) + 1]
            first, last = int(offsets[0]), int(offsets[-1])
            values = _each(self._values, lambda values: values[first:last], texts=True)
            return self._like(values, offsets - offsets[0])
        if not -len(self) <= i < len(self):
            raise IndexError(f"list {i} of {len(self)}")
        i %= len(self)
        first, last = self._offsets[i : i + 2].tolist()
        return _each(self._values, lambda values: self._give(values[first:last]), texts=True)

    def take(self, rows):
        """Some of the lists, in any order. `rows` are whole numbers, or a truth value for each list."""
        rows = _numbers_of(rows).to(self._offsets.device)
        starts = self._offsets[rows]
        counts = self._offsets[rows + 1] - starts
        offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        count = int(offsets[-1])
        entries = (starts - offsets[:-1]).repeat_interleave(counts, output_size=count)
        entries += torch.arange(count, device=rows.device)
        if not self._has_names():
            return self._like(_taken(self._values, entries), offsets)
        made = _done(lambda values: _taken(values, entries), list(self._values.values()), count > _MANY)
        return self._like(dict(zip(self._values, made)), offsets)

    @property
    def lengths(self):
        return self._give(self._offsets.diff().int() if self._library == "jax" else self._offsets.diff())

    def padded(self, length=None, fill=0):
        """A tensor `(lists, length)`, with `fill` behind the short lists, and one that is True where there are entries.

        Without `length` it is the longest one. Of longer lists, only the first entries are there.
        """
        lengths = self._offsets.diff()
        length = (int(lengths.max()) if len(self) else 0) if length is None else length
        steps = torch.arange(length, device=lengths.device)
        is_there = steps < lengths[:, None]
        places = (self._offsets[:-1, None] + steps)[is_there]

        def padded(values):
            _no_lists(values)
            made = values.new_full((len(self), length, *values.shape[1:]), fill)
            made[is_there] = values[places]
            return self._give(made)

        return _each(self._values, padded), self._give(is_there)

    def reduce(self, how):
        """One number for each list: its "sum", "mean", "min" or "max". Gradients flow through it.

        Entries that are NaN do not count. A list without any others has the sum 0, and NaN for the rest.
        """
        kinds = {"sum": "sum", "mean": "mean", "min": "amin", "max": "amax"}
        if how not in kinds:
            raise ValueError(f"how is one of {', '.join(kinds)}")
        rows = torch.arange(len(self), device=self._offsets.device).repeat_interleave(self._offsets.diff())

        def reduced(values):
            _no_lists(values)
            some = rows
            if values.is_floating_point():
                is_there = ~values.isnan()
                values, some = values[is_there], rows[is_there]
            elif how != "sum":
                # GPUs of a Mac have no floats with 64 bits.
                values = values.to(torch.float32 if values.device.type == "mps" else torch.float64)
            else:
                values = values.long()
            made = values.new_full((len(self),), 0 if how == "sum" else torch.nan)
            return self._give(made.scatter_reduce(0, some, values, kinds[how], include_self=how == "sum"))

        return _each(self._values, reduced)

    def stacked(self):
        """A tensor `(lists, length, …)`, if all lists have the same length. Images are lists of rows, which are lists
        of numbers, and get `(images, rows, columns)`. Texts become lists of lists."""
        length = self._length()

        def stacked(values):
            if _is_texts(values):
                texts = _texts(values)
                return [texts[i * length : (i + 1) * length] for i in range(len(self))]
            made = values._stacks() if isinstance(values, Ragged) else values
            return self._give(made.reshape(len(self), length, *made.shape[1:]))

        return _each(self._values, stacked, texts=True)

    def _stacks(self):
        if self._has_names():
            raise TypeError("the entries have several numbers each. Ask for one of them")
        return Ragged(self._values, self._offsets).stacked()

    def _length(self):
        lengths = self._offsets.diff()
        length = int(lengths[0]) if len(self) else 0
        if (lengths != length).any():
            raise ValueError(f"the lists have from {int(lengths.min())} to {int(lengths.max())} entries. See `padded`")
        return length

    def to_nested(self):
        """The lists as nested tensors of PyTorch, without a copy."""

        def nested(values):
            _no_lists(values)
            return torch.nested.nested_tensor_from_jagged(values, self._offsets)

        return _each(self._values, nested)

    def to(self, *device, **how):
        return self._change(lambda values: _moved(values, *device, **how))

    def pin_memory(self):
        return self._change(_pinned)

    def _change(self, change):
        return self._like(_each(self._values, change, texts=True), change(self._offsets))

    def _has_names(self):
        return isinstance(self._values, dict)

    def __reduce__(self):
        return Ragged, (self._values, self._offsets, self._library)

    def __repr__(self):
        def shown(values):
            if isinstance(values, Ragged):
                return repr(values)
            return "str" if _is_texts(values) else str(values.dtype)

        values = self._values
        if self._has_names() or isinstance(values, Ragged):
            values = _each(values, shown, texts=True)
        return f"Ragged({len(self)} lists, values={values})"


def _is_texts(column):
    # Arrow has them until a batch is ready, because it is faster than Python.
    return isinstance(column, (list, pa.Array))


def _texts(column):
    if isinstance(column, Ragged):
        return column._like(_each(column._values, _texts, texts=True), column._offsets)
    return column.to_pylist() if isinstance(column, pa.Array) else column


def _no_lists(values):
    if isinstance(values, Ragged):
        raise TypeError("the entries of these lists are lists too. See `stacked`, or take `values` for the inner ones")


def _has_arrow(column):
    """Whether there are texts in it that are still in Arrow."""
    if isinstance(column, Ragged):
        values = column._values
        return any(map(_has_arrow, values.values())) if isinstance(values, dict) else _has_arrow(values)
    return not column.is_ready() if isinstance(column, Batch) else isinstance(column, pa.Array)


def _each(values, change, texts=False):
    """The same change for a tensor, or for each one of a dict. `texts` says whether it also works for them."""
    if isinstance(values, dict):
        return {name: _each(value, change, texts) for name, value in values.items()}
    if _is_texts(values) and not texts:
        raise TypeError("lists of texts have no tensors")
    return change(values)


def _moved(column, *device, **how):
    """Like `Tensor.to`, but GPUs of a Mac get 32 bits for floats, because they do not know 64. Texts stay."""
    if _is_texts(column):
        return column
    if isinstance(column, (Ragged, Batch)):
        return column.to(*device, **how)
    where = how.get("device", device[0] if device else None)
    if column.dtype == torch.float64 and isinstance(where, (str, torch.device)) and torch.device(where).type == "mps":
        column = column.to(torch.float32)
    return column.to(*device, **how)


def _pinned(column):
    return column if _is_texts(column) else column.pin_memory()


def _taken(column, rows):
    if isinstance(column, pa.Array):
        return column.take(pa.array(rows.cpu().numpy()))
    if isinstance(column, list):
        return [column[i] for i in rows.tolist()]
    if isinstance(column, (Ragged, Batch)):
        return column.take(rows)
    return column.index_select(0, rows.to(column.device))


def _numbers_of(rows):
    rows = torch.as_tensor(rows)
    if rows.dtype == torch.bool:
        return rows.nonzero()[:, 0]
    return rows if len(rows) else rows.long()


def given(column, library, device=None):
    """A tensor of the CPU as an array of a library, without a copy where that is possible."""
    if library == "torch" or _is_texts(column):
        return _texts(column)
    if library == "numpy":
        return column.numpy()
    import jax

    if column.dtype in (torch.int64, torch.uint64, torch.float64) and not jax.config.jax_enable_x64:
        raise TypeError(
            f"JAX would make 32 bits of {column.dtype}, which changes numbers. Let it have 64 bits, with "
            'jax.config.update("jax_enable_x64", True), or leave such columns out'
        )
    return jax.device_put(column.numpy(), device)


class Batch(dict):
    """Rows of a catalog: a tensor for each column, a `Ragged` for lists, or a list of `str` for texts. A column that has
    several parts, other than the lists of a light curve, is a `Batch` too.

    Where a column lacks values, its numbers are NaN, or what `fill` said, and `valid(name)` is False.
    """

    def __init__(self, columns=(), valid=()):
        super().__init__(columns)
        self._valid = dict(valid)

    @property
    def rows(self):
        column = next(iter(self.values()), ())
        return column.rows if isinstance(column, Batch) else len(column)

    def valid(self, name):
        """Truth values that say which rows of a column have a number in the file."""
        if name in self._valid:
            return self._valid[name]
        column = self[name]
        if isinstance(column, (Ragged, Batch)) or _is_texts(column):
            raise TypeError(f"{name} has no single numbers")
        if isinstance(column, torch.Tensor):
            return torch.ones_like(column, dtype=torch.bool)
        return column.__array_namespace__().ones_like(column, dtype=bool)

    def _change(self, change, in_threads=False):
        made = _done(change, [*self.values(), *self._valid.values()], in_threads)
        return Batch(zip(self, made), zip(self._valid, made[len(self) :]))

    def __reduce__(self):
        return Batch, (dict(self), self._valid)

    def take(self, rows):
        """Some of the rows, in any order. `rows` are whole numbers, or a truth value for each row."""
        rows = _numbers_of(rows)
        return self._change(lambda column: _taken(column, rows), len(rows) > _MANY)

    def part(self, start, stop):
        """Rows that follow each other. Its tensors share their memory with this batch."""
        return self._change(
            lambda column: column.part(start, stop) if isinstance(column, Batch) else column[start:stop]
        )

    def to(self, *device, **how):
        """The same on another device. Texts stay where they are. Floats with 64 bits get 32 on GPUs of a Mac."""
        return self._change(lambda column: _moved(column, *device, **how))

    def pin_memory(self):
        return self._change(_pinned)

    def is_ready(self):
        """Whether all columns are what PyTorch should get, without texts that are still in Arrow."""
        return not any(map(_has_arrow, self.values()))

    def in_library(self, library, device=None):
        """The same rows for "torch", "numpy" or "jax", on a device of it."""

        def change(column):
            if isinstance(column, (Ragged, Batch)):
                return column.in_library(library, device)
            return given(_moved(column, device) if library == "torch" and device else column, library, device)

        return self._change(change)


def joined(batches):
    """The rows of several batches in one."""
    if len(batches) == 1:
        return batches[0]
    names = list(batches[0])
    valid = sorted({name for batch in batches for name in batch._valid})
    columns = [[batch[name] for batch in batches] for name in names]
    columns += [[batch.valid(name) for batch in batches] for name in valid]
    made = _done(_joined, columns, sum(batch.rows for batch in batches) > _MANY)
    return Batch(zip(names, made), zip(valid, made[len(names) :]))


def _done(work, columns, in_threads):
    """The same work for several columns."""
    if not in_threads or len(columns) < 2:
        return [work(column) for column in columns]
    with ThreadPoolExecutor(min(len(columns), torch.get_num_threads())) as pool:
        return list(pool.map(work, columns))


def _joined(columns):
    first = columns[0]
    if isinstance(first, pa.Array):
        return pa.concat_arrays(columns)
    if isinstance(first, torch.Tensor):
        return torch.cat(columns)
    if isinstance(first, Batch):
        return joined(columns)
    if isinstance(first, list):
        return [text for column in columns for text in column]
    ends = torch.stack([column._offsets[-1] for column in columns]).cumsum(0)
    offsets = [first._offsets, *(column._offsets[1:] + end for column, end in zip(columns[1:], ends))]
    values = [column._values for column in columns]
    if isinstance(values[0], dict):
        return Ragged({name: _joined([value[name] for value in values]) for name in values[0]}, torch.cat(offsets))
    return Ragged(_joined(values), torch.cat(offsets))


def batch_of(table, fill=None, pool=None):
    """All columns of a table of Arrow. Texts stay in Arrow until `Batch.in_library`."""
    fill = fill or {}
    valid = {}

    def made(name, column):
        return _column(column, name, fill, valid)

    columns = (map if pool is None else pool.map)(made, table.column_names, table.columns)
    return Batch(dict(zip(table.column_names, columns)), valid)


def batch_of_all(tables, fill=None):
    """One batch with the rows of several tables."""
    if len(tables) > 1:
        try:
            table = below(tables)
            if table.nbytes < _LARGE:
                return batch_of(table, fill)
            # Most of the time goes into copies, which threads can make at the same time.
            with ThreadPoolExecutor(min(4, os.cpu_count() or 1), "torchhats") as pool:
                return batch_of(table, fill, pool)
        except pa.ArrowInvalid:
            # Lists and texts of all of them together can have too many entries for the offsets of Arrow with 32 bits.
            pass
    return joined([batch_of(table, fill) for table in tables])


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
        return array
    if _is_list(kind):
        return _lists(array, name, fill)
    if pa.types.is_fixed_size_list(kind):
        inner = {}
        entries = array.values.slice(array.offset * kind.list_size, len(array) * kind.list_size)
        if array.null_count:
            # A vector that is missing lacks all of its numbers.
            is_there = pa.array(np.repeat(_bits(array), kind.list_size))
            entries = pc.if_else(is_there, entries, pa.scalar(None, entries.type))
        values = _column(entries, name, fill, inner)
        if not isinstance(values, torch.Tensor):
            # Lists of the same length, but not of numbers.
            return Ragged(_flat({"": values}), torch.arange(len(array) + 1) * kind.list_size)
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
    if pa.types.is_null(array.type):
        # A column without any value, for which whoever wrote it knew no type.
        array = array.cast(pa.float32())
    kind = array.type
    if pa.types.is_temporal(kind):
        # As many units since 1970 as the file has, such as microseconds.
        array = array.view(pa.int32() if kind.bit_width == 32 else pa.int64())
    elif not (pa.types.is_integer(kind) or pa.types.is_floating(kind) or pa.types.is_boolean(kind)):
        raise TypeError(f"column {name} has the type {kind}, for which there are no tensors. Leave it out of `columns`")
    is_there = value = None
    if array.null_count:
        is_there = torch.from_numpy(_bits(array))
        if name in fill:
            value = fill[name]
        elif pa.types.is_floating(array.type):
            value = np.nan
        else:
            raise ValueError(
                f"column {name} lacks some values, and {array.type} has no number for that. "
                f"Say what should be there with fill={{{name!r}: -1}}"
            )
        # An error if the type has no such number.
        made = pa.scalar(np.float16(value) if pa.types.is_float16(array.type) else value, array.type).as_py()
        if pa.types.is_integer(array.type) and made != value:
            raise ValueError(f"column {name} has the type {array.type}, which has no {value}")
    if pa.types.is_boolean(array.type):
        array = array if is_there is None else array.fill_null(value)
        return torch.from_numpy(array.to_numpy(zero_copy_only=False)), is_there
    # No copy. Arrow made this memory for the table that was just read, and nobody else has it.
    values = pa.Array.from_buffers(array.type, len(array), [None, array.buffers()[1]], offset=array.offset)
    values = torch.from_dlpack(values)
    if is_there is not None:
        # NumPy does it in this thread. PyTorch would start some more for each of those that read files.
        np.putmask(values.numpy(), ~is_there.numpy(), value)
    return values, is_there


def _bits(array):
    """Where an array of Arrow has values."""
    first, count = array.offset, len(array)
    bits = np.frombuffer(array.buffers()[0], np.uint8)[first >> 3 : (first + count + 7) >> 3]
    return np.unpackbits(bits, count=(first & 7) + count, bitorder="little")[first & 7 :].view(bool)


def _offsets(array, name):
    offsets = array.offsets.to_numpy().astype(np.int64)
    if array.null_count and np.diff(offsets)[~_bits(array)].any():
        # A list that is missing has no entries here, whatever the file has at its place.
        array = pc.fill_null(array, pa.scalar([], array.type))
        offsets = array.offsets.to_numpy().astype(np.int64)
    return array.values.slice(offsets[0], offsets[-1] - offsets[0]), torch.from_numpy(offsets - offsets[0])


def _lists(array, name, fill):
    values, offsets = _offsets(array, name)
    if pa.types.is_struct(values.type):
        fields = values.flatten() if values.null_count else [values.field(i) for i in range(values.type.num_fields)]
        parts = {field.name: _entries(part, f"{name}.{field.name}", fill) for field, part in zip(values.type, fields)}
        return Ragged(_flat(parts), offsets)
    return Ragged(_entries(values, name, fill), offsets)


def _flat(parts):
    """The parts of the entries of a list. Those of parts get both names with a dot."""
    made = {}
    for name, part in parts.items():
        if isinstance(part, Batch):
            made |= {f"{name}.{inner}" if name else inner: one for inner, one in _flat(part).items()}
        else:
            made[name] = part
    return made.get("", made) if len(made) == 1 else made


def _entries(array, name, fill):
    """What the lists have, which can be lists again. Nobody asks which of the entries were missing."""
    return _column(array, name, fill, {})


def _struct(array, name, fill):
    """Lists that belong together, such as the times and magnitudes of a light curve, or a `Batch` of other parts."""
    parts = {}
    offsets = None
    # A row that is missing as a whole lacks all of its parts.
    fields = array.flatten() if array.null_count else [array.field(i) for i in range(array.type.num_fields)]
    fields = [(field.name, _whole(part)) for field, part in zip(array.type, fields)]
    if not all(_is_list(field.type) for _, field in fields):
        valid = {}
        columns = {}
        for part, field in fields:
            inner = {}
            columns[part] = _column(field, f"{name}.{part}", fill, inner)
            if inner:
                (valid[part],) = inner.values()
        return Batch(columns, valid)
    for part, field in fields:
        lists = _lists(field, f"{name}.{part}", fill)
        if offsets is None:
            offsets = lists._offsets
        elif not torch.equal(offsets, lists._offsets):
            raise ValueError(
                f"the lists in {name} have different lengths. Ask for one of them, such as {name}.{fields[0][0]}"
            )
        parts[part] = lists._values
    return Ragged(parts, offsets)

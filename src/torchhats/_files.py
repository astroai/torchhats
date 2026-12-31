"""Bytes of files, on a disk or on a server."""

import bisect
import io
import time
from functools import partial

import pyarrow as pa

# The first request asks for so much of the end of a file. That has the footer, and the index of pages of most files.
_END = 1 << 18
# Requests are not longer than this, because servers send several at once faster than one.
_LONGEST = 1 << 23
_AT_ONCE = 16
# So much of a long column is in memory at once.
_WINDOW = 1 << 26
# Bytes between two pieces that cost less than another request.
_GAP = 1 << 17


class Near:
    """A file on a disk."""

    # Fewer bytes than this are not worth the search for pages.
    small = 1 << 24

    def __init__(self, place):
        self.file = pa.OSFile(place)
        self._size = self.file.size()

    def footer(self):
        """The bytes of the footer, without the eight at the end."""
        stop = max(self._size - 8, 0)
        (end,) = self.read([(stop, self._size)])
        return self.read([(max(stop - _footer_size(end), 0), stop)])[0]

    def guess(self, size):
        """How large the file may be, for those that do not know it."""

    def read(self, ranges):
        """The bytes from each start to its stop."""
        found = [memoryview(self.file.read_at(stop - start, start)) for start, stop in ranges]
        if any(len(one) != stop - start for one, (start, stop) in zip(found, ranges)):
            raise OSError("the file ends too early")
        return found


class Far:
    """A file that fsspec reads, with one trip for its end, and one for all pieces that somebody asks for together."""

    small = 1 << 20

    def __init__(self, files, place):
        self._files, self._place = files, place
        end = again(lambda: files.cat_file(place, start=-_END))
        self._end = memoryview(end)
        # A server that knows no ranges sends the whole file, and small files are shorter than what was asked for.
        self._size = len(end) if len(end) != _END else None
        size = _footer_size(self._end[-8:])
        if size + 8 > len(end):
            self._end = memoryview(again(lambda: files.cat_file(place, start=-size - 8)))
            if len(self._end) != size + 8:
                raise OSError(f"{place} is no file of Parquet, or a damaged one")

    def end(self):
        """The end of the file, with its footer."""
        return self._end

    def footer(self):
        return self._end[len(self._end) - 8 - _footer_size(self._end[-8:]) : -8]

    def guess(self, size):
        if self._size != len(self._end):
            self._size = size

    def read(self, ranges):
        known = self._size - len(self._end) if self._size is not None else None
        found = [None] * len(ranges)
        asked = []
        for i, (start, stop) in enumerate(ranges):
            if stop <= start:
                found[i] = memoryview(b"")
            elif known is not None and start >= known:
                found[i] = self._end[start - known : stop - known]
            else:
                asked.append(i)
        asked.sort(key=lambda i: ranges[i])
        pieces = []
        for i in asked:
            start, stop = ranges[i]
            if pieces and start - pieces[-1][1] <= _GAP:
                pieces[-1][1] = max(pieces[-1][1], stop)
                pieces[-1][2].append(i)
            else:
                pieces.append([start, stop, [i]])
        parts = [(at, min(at + _LONGEST, stop)) for start, stop, _ in pieces for at in range(start, stop, _LONGEST)]
        if parts:
            data = iter(again(lambda: self._ask(parts)))
        for start, stop, some in pieces:
            whole = [next(data) for _ in range(start, stop, _LONGEST)]
            whole = memoryview(whole[0] if len(whole) == 1 else b"".join(whole))
            for i in some:
                found[i] = whole[ranges[i][0] - start : ranges[i][1] - start]
        return found

    def _ask(self, parts):
        starts, stops = zip(*parts)
        # Servers belong to others too, so there is a limit on requests at the same time.
        how = {"batch_size": _AT_ONCE} if self._files.async_impl else {}
        data = self._files.cat_ranges([self._place] * len(parts), list(starts), list(stops), on_error="raise", **how)
        if any(len(one) != stop - start for one, (start, stop) in zip(data, parts)):
            raise OSError(f"{self._place} ends too early, or its server sends other bytes than one asks for")
        return data


class _File(io.RawIOBase):
    """What pyarrow wants to see of a file."""

    _at = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, to, whence=0):
        # Nobody has asked how long the file is, and pyarrow only checks that its columns are not behind the end.
        self._at = to + (0, self._at, 1 << 62)[whence]
        return self._at

    def tell(self):
        return self._at

    def read(self, size=-1):
        start, self._at = self._at, self._at + size
        return self._between(start, self._at)


class Pieces(_File):
    """Parts of a file that were read before."""

    def __init__(self, source, ranges):
        self._source = source
        self._pieces = dict(zip(ranges, source.read(ranges)))

    def _between(self, start, stop):
        if (start, stop) in self._pieces:
            return self._pieces.pop((start, stop))
        return self._source.read([(start, stop)])[0]


class Windows(_File):
    """Long parts of a file. Somebody reads each of them from its start on, and only a little of it is in memory."""

    def __init__(self, source, ranges):
        self._source = source
        self._ranges = sorted(ranges)
        self._windows = [(start, memoryview(b"")) for start, _ in self._ranges]

    def _between(self, start, stop):
        i = bisect.bisect_right(self._ranges, start, key=lambda one: one[0]) - 1
        first, known = self._windows[i]
        if not first <= start <= stop <= first + len(known):
            rest = known[start - first :] if first <= start < first + len(known) else memoryview(b"")
            at = start + len(rest)
            (more,) = self._source.read([(at, max(stop, min(at + _WINDOW, self._ranges[i][1])))])
            first, known = start, memoryview(b"".join((rest, more))) if len(rest) else more
            self._windows[i] = first, known
        return known[start - first : stop - first]


def _footer_size(end):
    if len(end) != 8 or bytes(end[4:]) != b"PAR1":
        raise OSError("this is no file of Parquet, or a damaged one")
    return int.from_bytes(end[:4], "little")


def again(ask):
    """What `ask` returns, which can take some tries over a network."""
    for wait in (0.2, 1.0, None):
        try:
            return ask()
        except (FileNotFoundError, PermissionError, NotImplementedError, TypeError):
            raise
        except Exception as error:
            if wait is None or _is_final(error):
                raise
            time.sleep(wait)


def _is_final(error):
    """Whether a server of the web will say the same again, for example that nobody may read a file."""
    code = getattr(error, "status", None)
    return isinstance(code, int) and 400 <= code < 500 and code not in (408, 425, 429)


def texts(files, places):
    """The bytes of some small files, with one trip for all, and None for those that are not there."""
    found = files.cat(places, on_error="return")
    made, refused = [], None
    for place in places:
        text = found.get(place)
        if isinstance(text, Exception) and not isinstance(text, FileNotFoundError):
            try:
                text = again(partial(files.cat_file, place))
            except FileNotFoundError:
                text = None
            except Exception as error:
                if not isinstance(error, PermissionError) and not _is_final(error):
                    raise
                # Some servers say this of files that are not there. It is an error if they say it of all.
                text, refused = None, error
        made.append(text if isinstance(text, bytes) else None)
    if refused is not None and not any(made):
        raise refused
    return made

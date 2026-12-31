"""Which places of two lists are close to each other on the sky, on any device."""

import math
from typing import NamedTuple

import torch

from ._sky import degrees

_ARCSEC = 3600.0
# Pairs that are compared at once, for the memory.
_AT_ONCE = 1 << 24
# So many places say how close to each other they are.
_SAMPLE = 1 << 16
# Smaller cubes would have too many numbers for 64 bits.
_FINEST = 4e-6
# An odd number with bits all over it, for a table by the numbers of cubes.
_MIX = -7046029254386353131


class Matches(NamedTuple):
    """Pairs of places, in the order of the first list, and for each of those with the nearest one first."""

    left: torch.Tensor  # rows of the first list
    right: torch.Tensor  # rows of the second one
    arcsec: torch.Tensor  # how far they are from each other


def _vectors(ra, dec):
    ra, dec = torch.deg2rad(ra), torch.deg2rad(dec)
    return torch.stack([torch.cos(dec) * torch.cos(ra), torch.cos(dec) * torch.sin(ra), torch.sin(dec)], -1)


def _places(ra, dec, device=None):
    ra = degrees(ra, device)
    return _vectors(ra, degrees(dec, ra.device))


def separation(ra, dec, other_ra, other_dec):
    """The angle between places in arcseconds, for each row. All places are in degrees.

    It is right for tiny angles, and gradients flow through it to the places.
    """
    here = _places(ra, dec)
    there = _places(other_ra, other_dec, here.device)
    return _angle(torch.linalg.vector_norm(here - there, dim=-1))


def _angle(chord):
    return torch.rad2deg(2 * torch.asin((chord / 2).clamp(max=1))) * _ARCSEC


def match(ra, dec, other_ra, other_dec, arcsec=1.0, *, neighbours=1, beyond=0.0):
    """The nearest places of a second list for each place of a first one, as `Matches`.

    ra, dec, other_ra, other_dec: tensors or anything that becomes one, in degrees. It is calculated where `ra` is, with
        64 bits, which GPUs of a Mac do not have.
    arcsec: how far a neighbour can be.
    neighbours: how many each place gets. None is for all of them.
    beyond: neighbours that are not farther than this are left out, for example the place itself. 0 keeps all.

    `Matches.arcsec` has gradients if the places have them.
    """
    if not 0 < arcsec <= 180 * _ARCSEC or not 0 <= beyond < arcsec:
        raise ValueError("the distance is above that of `beyond`, and not more than half of the sky")
    if neighbours is not None and neighbours < 1:
        raise ValueError("there is at least one neighbour, or None for all")
    here = _places(ra, dec)
    there = _places(other_ra, other_dec, here.device)
    with torch.no_grad():
        left, right, square = _pairs(here, there, arcsec, beyond)
        if neighbours == 1:
            least = square.new_full((len(here),), torch.inf).scatter_reduce_(0, left, square, "amin")
            is_near = square == least.index_select(0, left)
            left, right, square = left[is_near], right[is_near], square[is_near]
        # The nearest one first, and those with the same distance in the order of the second list.
        order = torch.argsort(right, stable=True)
        order = order[torch.argsort(square[order], stable=True)]
        order = order[torch.argsort(left[order], stable=True)]
        left, right = left[order], right[order]
        if neighbours is not None:
            begins = torch.searchsorted(left, left)
            is_near = torch.arange(len(left), device=left.device) - begins < neighbours
            left, right = left[is_near], right[is_near]
    return Matches(left, right, _angle(torch.linalg.vector_norm(here[left] - there[right], dim=-1)))


def _pairs(here, there, arcsec, beyond):
    """All pairs that are close enough, and the squares of their distances through the sphere."""
    farthest, nearest = (2 * math.sin(math.radians(one / _ARCSEC / 2)) for one in (arcsec, beyond))
    # Cubes around all places. The second list has its places in a table, by the cube of each. A place of the first list
    # looks into its own cube, and into the next one along each axis if that is near enough.
    edge = _edge(there, farthest)
    count = int(2.0 / edge) + 3
    room = farthest * (1 + 1e-9) + 1e-15
    low = _cubes(here - room, edge)
    has_next = _cubes(here + room, edge) > low
    # Places that are NaN have no neighbours.
    rows = [here[:, 0].isfinite().nonzero()[:, 0]]
    cubes = [_number(low, count).index_select(0, rows[0])]
    for axis, step in enumerate((count * count, count, 1)):
        for some, there_are in zip(list(rows), list(cubes)):
            more = has_next[:, axis].index_select(0, some).nonzero()[:, 0]
            rows.append(some.index_select(0, more))
            cubes.append(there_are.index_select(0, more) + step)
    rows, cubes = torch.cat(rows), torch.cat(cubes)
    numbers = _number(_cubes(there, edge), count)
    bits = min(max((4 * min(len(cubes), len(numbers))).bit_length(), 10), 26)
    first, counts, order = _table(_slots(numbers, bits), _slots(cubes, bits), bits)
    some = counts.nonzero()[:, 0]
    rows, cubes, first, counts = (one.index_select(0, some) for one in (rows, cubes, first, counts))
    ends = counts.cumsum(0)
    found, start = [], 0
    while start < len(rows) or not found:
        before = ends[start - 1].item() if start else 0
        stop = max(int(torch.searchsorted(ends, before + _AT_ONCE, right=True)), start + 1)
        number = counts[start:stop]
        shift = first[start:stop] - (ends[start:stop] - number - before)
        entry = torch.arange(len(number), device=here.device).repeat_interleave(number)
        left = rows[start:stop].index_select(0, entry)
        at = torch.arange(len(entry), device=here.device) + shift.index_select(0, entry)
        right = order.index_select(0, at)
        square = (here.index_select(0, left) - there.index_select(0, right)).square().sum(-1)
        is_near = square <= farthest**2
        if beyond > 0:
            is_near &= square > nearest**2
        # Several cubes can have the same place in the table.
        is_near &= numbers.index_select(0, right) == cubes[start:stop].index_select(0, entry)
        found.append((left[is_near], right[is_near], square[is_near]))
        start = stop
    return tuple(torch.cat(some) for some in zip(*found))


def _cubes(places, edge):
    return ((places + 1) / edge + 1).long()


def _number(cubes, count):
    x, y, z = cubes.unbind(-1)
    return (x * count + y) * count + z


def _edge(places, farthest):
    """How large the cubes are. In large ones, few places need the next cube too, but each has more to compare."""
    some = places[:: max(len(places) // _SAMPLE, 1)]
    for times in (16, 8, 4):
        edge = max(times * farthest, _FINEST)
        _, counts = torch.unique(_number(_cubes(some, edge), int(2.0 / edge) + 3), return_counts=True)
        # About how many others a place has in its cube.
        if (counts * (counts - 1)).sum().item() * len(places) <= 3 * max(len(some), 1) ** 2:
            return edge
    return max(2 * farthest, _FINEST)


def _slots(numbers, bits):
    """Where numbers of cubes go in a table: the first bits of a product that mixes them well."""
    return (numbers * _MIX >> (64 - bits)) & ((1 << bits) - 1)


def _table(slots, wanted, bits):
    """For each wanted slot, where its rows begin in an order, and how many there are, and that order."""
    is_wanted = torch.zeros(1 << bits, dtype=torch.bool, device=slots.device).index_fill_(0, wanted, True)
    rows = is_wanted.index_select(0, slots).nonzero()[:, 0]
    slots, order = torch.sort(slots.index_select(0, rows), stable=True)
    used, counts = torch.unique_consecutive(slots, return_counts=True)
    table = torch.zeros((1 << bits, 2), dtype=torch.long, device=slots.device)
    table[used] = torch.stack([counts.cumsum(0) - counts, counts], -1)
    first, counts = table.index_select(0, wanted).unbind(-1)
    return first, counts, rows.index_select(0, order)

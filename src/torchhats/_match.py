"""Which places of two lists are close to each other on the sky, on any device."""

from typing import NamedTuple

import torch

_ARCSEC = 3600.0
# Pairs that are compared at once, for the memory.
_AT_ONCE = 1 << 24


class Matches(NamedTuple):
    """Pairs of places, in the order of the first list, and for each of those with the nearest one first."""

    left: torch.Tensor  # rows of the first list
    right: torch.Tensor  # rows of the second one
    arcsec: torch.Tensor  # how far they are from each other


def _vectors(ra, dec):
    ra, dec = torch.deg2rad(ra), torch.deg2rad(dec)
    return torch.stack([torch.cos(dec) * torch.cos(ra), torch.cos(dec) * torch.sin(ra), torch.sin(dec)], -1)


def _places(ra, dec, device=None):
    # With the type, because floats of Python become 32 bits otherwise, and those are only good for 0.1 arcseconds.
    ra = torch.as_tensor(ra, dtype=torch.float64, device=device)
    return _vectors(ra, torch.as_tensor(dec, dtype=torch.float64, device=ra.device))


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
    device = here.device
    none = torch.empty(0, dtype=torch.long, device=device)
    if not len(here) or not len(there):
        return none, none, none.to(torch.float64)
    farthest = 2 * torch.sin(torch.deg2rad(torch.tensor(arcsec / _ARCSEC / 2, dtype=torch.float64))).item()
    nearest = 2 * torch.sin(torch.deg2rad(torch.tensor(beyond / _ARCSEC / 2, dtype=torch.float64))).item()
    # Cubes around all places. A place has neighbours in one or two of them along each axis. They are numbered so that
    # those along z follow each other, and one search finds both.
    edge = max(2 * farthest, 4e-6)
    count = int(2.0 / edge) + 3

    def cubes(places):
        return ((places + 1) / edge + 1).long()

    x, y, z = cubes(there).unbind(-1)
    numbers, order = torch.sort((x * count + y) * count + z)
    room = farthest * (1 + 1e-9) + 1e-15
    low, high = cubes(here - room), cubes(here + room)
    found = []
    for x_is_high in (False, True):
        for y_is_high in (False, True):
            is_new = torch.ones(len(here), dtype=torch.bool, device=device)
            if x_is_high:
                is_new &= high[:, 0] > low[:, 0]
            if y_is_high:
                is_new &= high[:, 1] > low[:, 1]
            rows = is_new.nonzero()[:, 0]
            column = (high if x_is_high else low)[rows, 0] * count + (high if y_is_high else low)[rows, 1]
            first = torch.searchsorted(numbers, column * count + low[rows, 2])
            number = torch.searchsorted(numbers, column * count + high[rows, 2], right=True) - first
            some = number.nonzero()[:, 0]
            rows, first, number = rows[some], first[some], number[some]
            ends = number.cumsum(0)
            start = 0
            while start < len(rows):
                before = ends[start - 1].item() if start else 0
                stop = max(int(torch.searchsorted(ends, before + _AT_ONCE, right=True)), start + 1)
                counts = number[start:stop]
                left = rows[start:stop].repeat_interleave(counts)
                shift = first[start:stop] - (ends[start:stop] - counts - before)
                right = order[torch.arange(len(left), device=device) + shift.repeat_interleave(counts)]
                square = (here[left] - there[right]).square().sum(-1)
                is_near = square <= farthest**2
                if beyond > 0:
                    is_near &= square > nearest**2
                found.append((left[is_near], right[is_near], square[is_near]))
                start = stop
    if not found:
        return none, none, none.to(torch.float64)
    return tuple(torch.cat(some) for some in zip(*found))

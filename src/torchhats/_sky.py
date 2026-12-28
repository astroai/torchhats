"""Places on the sky, and the pixels of HEALPix in its nested order."""

import numpy as np

# The column `_healpix_29` of HATS has pixels of this order.
FINEST = 29
# The twelve large pixels: their row, and their column in eighths of the sky.
_ROWS = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4])
_COLUMNS = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7])


def vectors(ra, dec):
    """Unit vectors of places in degrees, along a new last axis."""
    ra, dec = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def distances(one, other):
    """Angles between unit vectors in radians, also right for tiny ones, where the cosine is not."""
    return 2 * np.arcsin(np.clip(np.linalg.norm(one - other, axis=-1) / 2, 0, 1))


def _every_other_bit(number):
    number = number & 0x5555555555555555
    for shift, mask in (
        *((1, 0x3333333333333333), (2, 0x0F0F0F0F0F0F0F0F), (4, 0x00FF00FF00FF00FF)),
        *((8, 0x0000FFFF0000FFFF), (16, 0x00000000FFFFFFFF)),
    ):
        number = (number | number >> shift) & mask
    return number


def centers(order, pixels):
    """Unit vectors of the middles of pixels."""
    pixels = np.asarray(pixels, np.int64)
    side = 1 << order
    face, inner = pixels >> 2 * order, pixels & (side * side - 1)
    x, y = _every_other_bit(inner), _every_other_bit(inner >> 1)
    ring = _ROWS[face] * side - x - y - 1
    # Rings around the poles get shorter. This is how many pixels of a ring one of the large pixels has.
    count = np.minimum(np.minimum(ring, 4 * side - ring), side)
    height = np.where(count < side, 1 - count**2 / (3 * side**2), np.abs(2 * side - ring) * 2 / (3 * side))
    z = np.copysign(height, 2 * side - ring)
    angle = (_COLUMNS[face] * count + x - y) * (np.pi / 4) / count
    radius = np.sqrt(1 - z * z)
    return np.stack([radius * np.cos(angle), radius * np.sin(angle), z], -1)


def widest(order):
    """No point of a pixel is farther from its middle, in radians."""
    side = 1 << order
    corner = 1 - (1 - 1 / side) ** 2 / 3
    middle, angle = 2 / 3, np.pi / (4 * side)
    one = np.array([np.sqrt(1 - middle**2) * np.cos(angle), np.sqrt(1 - middle**2) * np.sin(angle), middle])
    return float(distances(one, np.array([np.sqrt(1 - corner**2), 0, corner])))


def around(order, pixel, center, radius):
    """The pixels of the finest order that a circle can touch within one pixel, as sorted ranges (n, 2).

    They can have some more, but never lack one. `center` is a unit vector, and `radius` is in radians.
    """
    pixels = np.array([pixel], np.int64)
    last = min(order + 10, FINEST)
    while True:
        # A little more, because numbers are rounded.
        near = distances(centers(order, pixels), center) <= (radius + widest(order)) * (1 + 1e-9) + 1e-12
        pixels = pixels[near]
        if order == last or widest(order) < radius / 8 or not len(pixels):
            break
        order += 1
        pixels = (pixels[:, None] * 4 + np.arange(4)).ravel()
    shift = 2 * (FINEST - order)
    starts, ends = pixels << shift, (pixels + 1) << shift
    if len(pixels) > 1:
        is_new = np.append(True, starts[1:] != ends[:-1])
        starts, ends = starts[is_new], ends[np.append(is_new[1:], True)]
    return np.stack([starts, ends], -1)

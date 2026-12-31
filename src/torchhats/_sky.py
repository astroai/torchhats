"""Places on the sky, and the pixels of HEALPix in its nested order."""

import numpy as np
import torch

# The column `_healpix_29` of HATS has pixels of this order.
FINEST = 29
# The twelve large pixels: their row, and their column in eighths of the sky.
_ROWS = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4])
_COLUMNS = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7])
# For a step over an edge of a large pixel: which one is there, by the direction and the one it starts from.
_NEXT = np.array(
    [
        [8, 9, 10, 11, -1, -1, -1, -1, 10, 11, 8, 9],
        [5, 6, 7, 4, 8, 9, 10, 11, 9, 10, 11, 8],
        [-1, -1, -1, -1, 5, 6, 7, 4, -1, -1, -1, -1],
        [4, 5, 6, 7, 11, 8, 9, 10, 11, 8, 9, 10],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        [1, 2, 3, 0, 0, 1, 2, 3, 5, 6, 7, 4],
        [-1, -1, -1, -1, 7, 4, 5, 6, -1, -1, -1, -1],
        [3, 0, 1, 2, 3, 0, 1, 2, 4, 5, 6, 7],
        [2, 3, 0, 1, -1, -1, -1, -1, 0, 1, 2, 3],
    ]
)
# How its axes lie there: 1 turns x around, 2 turns y around, and 4 swaps them. By the direction, and the row of the pixel.
_TURNS = np.array([[0, 0, 3], [0, 0, 6], [0, 0, 0], [0, 0, 5], [0, 0, 0], [5, 0, 0], [0, 0, 0], [6, 0, 0], [3, 0, 0]])


def vectors(ra, dec):
    """Unit vectors of places in degrees, along a new last axis."""
    ra, dec = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def degrees_of(vectors):
    """The right ascensions and declinations of vectors, in degrees."""
    x, y, z = np.moveaxis(vectors, -1, 0)
    return np.degrees(np.arctan2(y, x)) % 360, np.degrees(np.arctan2(z, np.hypot(x, y)))


def distances(one, other):
    """Angles between unit vectors in radians, also right for tiny ones, where the cosine is not."""
    return 2 * np.arcsin(np.clip(np.linalg.norm(one - other, axis=-1) / 2, 0, 1))


def degrees(values, device=None):
    """Numbers with 64 bits, as a tensor. Those of Python would have 32 otherwise, which are only good for 0.1
    arcseconds."""
    if isinstance(values, np.ndarray) and not values.flags.writeable:
        # PyTorch warns about memory that nobody may change, such as that of Arrow.
        values = values.copy()
    return torch.as_tensor(values, dtype=torch.float64, device=device)


def distinct(numbers):
    """Each whole number once, in their order. NumPy has a slower way, which makes a table of them."""
    numbers = np.sort(np.asarray(numbers), axis=None)
    is_new = np.ones(len(numbers), bool)
    np.not_equal(numbers[1:], numbers[:-1], out=is_new[1:])
    return numbers[is_new]


def _every_other_bit(number):
    number = number & 0x5555555555555555
    for shift, mask in (
        *((1, 0x3333333333333333), (2, 0x0F0F0F0F0F0F0F0F), (4, 0x00FF00FF00FF00FF)),
        *((8, 0x0000FFFF0000FFFF), (16, 0x00000000FFFFFFFF)),
    ):
        number = (number | number >> shift) & mask
    return number


def _with_gaps(number):
    """The bits of a number with a zero between each two."""
    for shift, mask in (
        *((16, 0x0000FFFF0000FFFF), (8, 0x00FF00FF00FF00FF), (4, 0x0F0F0F0F0F0F0F0F)),
        *((2, 0x3333333333333333), (1, 0x5555555555555555)),
    ):
        number = (number | number << shift) & mask
    return number


def pixels(order, ra, dec):
    """The pixels of HEALPix in which places are, in its nested order, as whole numbers with 64 bits.

    `ra` and `dec` are tensors or anything that becomes one, in degrees. It is calculated where `ra` is.
    """
    if not 0 <= order <= FINEST:
        raise ValueError(f"HEALPix has the orders from 0 to {FINEST}")
    ra = degrees(ra)
    dec = degrees(dec, ra.device)
    side = 1 << order
    z = torch.sin(torch.deg2rad(dec))
    # In quarters of a circle, from 0 to 4. What is a little less than 0 can become 360 when it is rounded.
    quarters = torch.remainder(ra, 360.0) / 90.0
    quarters = torch.where(quarters >= 4, 0.0, quarters)
    # Near the equator, lines of equal x and y are straight in z and the angle.
    along, across = side * (0.5 + quarters), side * (z * 0.75)
    down, up = (along - across).floor().long(), (along + across).floor().long()
    one, other = down >> order, up >> order
    face = torch.where(one == other, one % 4 + 4, torch.where(one < other, one, other + 8))
    x, y = up & (side - 1), side - (down & (side - 1)) - 1
    # Around the poles. The cosine has all digits there, where 1 - z has lost them.
    corner = quarters.floor().clamp(max=3)
    inner = quarters - corner
    from_pole = side * torch.cos(torch.deg2rad(dec)).abs() / torch.sqrt((1 + z.abs()) / 3)
    down = (inner * from_pole).long().clamp(max=side - 1)
    up = ((1 - inner) * from_pole).long().clamp(max=side - 1)
    is_polar, is_north = z.abs() > 2 / 3, z > 0
    face = torch.where(is_polar, corner.long() + torch.where(is_north, 0, 8), face)
    x = torch.where(is_polar, torch.where(is_north, side - 1 - up, down), x)
    y = torch.where(is_polar, torch.where(is_north, side - 1 - down, up), y)
    return (face << 2 * order) + _with_gaps(x) + (_with_gaps(y) << 1)


def with_neighbours(order, pixels):
    """The pixels and all that touch them, sorted and each of them once."""
    pixels = np.asarray(pixels, np.int64)
    side = 1 << order
    face, inner = pixels >> 2 * order, pixels & (side * side - 1)
    x, y = _every_other_bit(inner), _every_other_bit(inner >> 1)
    found = [pixels]
    for right, up in ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)):
        there_x, there_y = x + right, y + up
        direction = 4 + (there_x >= side) - (there_x < 0).astype(np.int64)
        direction += 3 * ((there_y >= side) - (there_y < 0).astype(np.int64))
        there_x, there_y = there_x % side, there_y % side
        there, turns = _NEXT[direction, face], _TURNS[direction, face >> 2]
        there_x = np.where(turns & 1, side - 1 - there_x, there_x)
        there_y = np.where(turns & 2, side - 1 - there_y, there_y)
        there_x, there_y = np.where(turns & 4, there_y, there_x), np.where(turns & 4, there_x, there_y)
        # Some corners belong to three pixels only.
        found.append(((there << 2 * order) + _with_gaps(there_x) + (_with_gaps(there_y) << 1))[there >= 0])
    return distinct(np.concatenate(found))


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


def order_for(radius):
    """The finest order at which a circle of this many radians is within a pixel and those that touch it."""
    # The narrowest place of a pixel is wider than half of the square root of its area, which the tests measure.
    order = int(np.floor(np.log2(np.sqrt(np.pi / 3) / 2 / max(radius, 1e-12))))
    return min(order, FINEST)


def around(order, pixels, radius, finest=FINEST):
    """Ranges with everything that is not farther than some radians from pixels, and with these pixels. What it has more
    than that gets less with the order `finest`."""
    fine = max(min(order_for(radius), finest), 0)
    if fine <= order:
        return ranges_of(fine, with_neighbours(fine, np.asarray(pixels) >> 2 * (order - fine)))
    # The fine pixels along the four edges, and all that touch them.
    side = np.arange(1 << (fine - order))
    x = np.concatenate([side, side, side * 0, side * 0 + side[-1]])
    y = np.concatenate([side * 0, side * 0 + side[-1], side, side])
    edges = (np.asarray(pixels)[:, None] << 2 * (fine - order)) + _with_gaps(x) + (_with_gaps(y) << 1)
    return either(ranges_of(order, distinct(pixels)), ranges_of(fine, with_neighbours(fine, edges.ravel())))


# Ranges of pixels of the finest order: an array (n, 2) with the first one and that behind the last one, sorted and apart.


def ranges_of(order, pixels):
    """The ranges of sorted pixels of any order."""
    pixels = np.asarray(pixels, np.int64)
    shift = 2 * (FINEST - order)
    return united(pixels << shift, (pixels + 1) << shift)


def cells_of(order, ranges):
    """The pixels of an order that have something of the ranges. It is the other way round of `ranges_of`."""
    shift = 2 * (FINEST - order)
    first, last = ranges[:, 0] >> shift, ranges[:, 1] - 1 >> shift
    counts = last - first + 1
    return distinct(np.arange(counts.sum()) + np.repeat(first - (np.cumsum(counts) - counts), counts))


def united(starts, stops):
    """Ranges without gaps or overlaps between them, from some that are sorted by where they start."""
    if not len(starts):
        return np.empty((0, 2), np.int64)
    ends = np.maximum.accumulate(stops)
    is_new = np.append(True, starts[1:] > ends[:-1])
    return np.stack([starts[is_new], ends[np.append(is_new[1:], True)]], -1)


def touched(ranges, starts, stops):
    """Which of the ranges between some starts and stops have something of the other ones."""
    at = np.searchsorted(ranges[:, 1], starts, "right")
    found = at < len(ranges)
    found[found] = ranges[at[found], 0] < stops[found]
    return found


def common(one, other):
    """What is in both."""
    first = np.searchsorted(other[:, 1], one[:, 0], "right")
    count = np.maximum(np.searchsorted(other[:, 0], one[:, 1], "left") - first, 0)
    mine = np.repeat(np.arange(len(one)), count)
    theirs = np.arange(len(mine)) - np.repeat(np.cumsum(count) - count, count) + np.repeat(first, count)
    return np.stack([np.maximum(one[mine, 0], other[theirs, 0]), np.minimum(one[mine, 1], other[theirs, 1])], -1)


def either(*ranges):
    """What is in any of them."""
    ranges = np.concatenate(ranges)
    return united(*ranges[np.argsort(ranges[:, 0], kind="stable")].T)


def without(one, other):
    """What is in the first and not in the second."""
    starts = np.append(0, other[:, 1])
    stops = np.append(other[:, 0], 12 << 2 * FINEST)
    is_there = starts < stops
    return common(one, np.stack([starts[is_there], stops[is_there]], -1))


def within(ranges, pixels):
    """Which pixels of the finest order are in the ranges."""
    if len(ranges) < len(pixels) and (pixels[1:] >= pixels[:-1]).all():
        # Rows of a file are in this order, and it is faster to look for the ends of the ranges among them.
        first, last = np.searchsorted(pixels, ranges[:, 0]), np.searchsorted(pixels, ranges[:, 1])
        is_there = first < last
        steps = np.zeros(len(pixels) + 1, np.int8)
        steps[first[is_there]] = 1
        steps[last[is_there]] -= 1
        return np.cumsum(steps[:-1], dtype=np.int8).view(bool)
    at = np.searchsorted(ranges[:, 1], pixels, "right")
    found = at < len(ranges)
    found[found] = ranges[at[found], 0] <= pixels[found]
    return found


class Region:
    """A part of the sky. `size` in radians says how fine its edge has to be seen."""

    size = 0.0

    def may_touch(self, middles, radius):
        """False for circles around unit vectors that surely have nothing of the region."""
        raise NotImplementedError

    def has(self, ra, dec):
        """Which places in degrees are in the region."""
        raise NotImplementedError

    def touches(self, orders, pixels):
        """Which pixels of several orders the region can touch."""
        found = np.zeros(len(pixels), bool)
        for order in np.unique(orders):
            rows = np.flatnonzero(orders == order)
            some, last = pixels[rows], min(order + 10, FINEST)
            while len(rows):
                rows, some = self._near(order, some, rows)
                # One with its middle in the region is certain. The others are cut until they are as fine as in `ranges`.
                found[rows[self.may_touch(centers(order, some), 0.0)]] = True
                is_open = ~found[rows]
                rows, some = rows[is_open], some[is_open]
                if order == last or widest(order) < self.size / 8:
                    found[rows] = True
                    break
                order += 1
                rows, some = np.repeat(rows, 4), (some[:, None] * 4 + np.arange(4)).ravel()
        return found

    def _near(self, order, pixels, *more):
        """Only the pixels that the region can touch."""
        # A little more, because numbers are rounded.
        is_near = self.may_touch(centers(order, pixels), widest(order) * (1 + 1e-9) + 1e-12)
        return *(some[is_near] for some in more), pixels[is_near]

    def ranges(self, order, pixel):
        """The ranges of the finest order that the region can touch within one pixel. They can have some more pixels, but
        never lack one."""
        pixels = np.array([pixel], np.int64)
        last = min(order + 10, FINEST)
        while True:
            (pixels,) = self._near(order, pixels)
            if order == last or widest(order) < self.size / 8 or not len(pixels):
                return ranges_of(order, pixels)
            order += 1
            pixels = (pixels[:, None] * 4 + np.arange(4)).ravel()


class Cone(Region):
    """A circle, in degrees."""

    def __init__(self, ra, dec, radius):
        if not 0 <= radius <= 180:
            raise ValueError("the radius is between 0 and 180 degrees")
        _check(ra, dec)
        self.center = vectors(ra, dec)
        self.size = float(np.radians(radius))

    def may_touch(self, middles, radius):
        return distances(middles, self.center) <= self.size * (1 + 1e-9) + radius

    def has(self, ra, dec):
        return distances(vectors(ra, dec), self.center) <= self.size


class Box(Region):
    """All places between two right ascensions and two declinations, in degrees. The edges belong to it."""

    def __init__(self, ra=None, dec=None):
        (self.west, self.east), (self.south, self.north) = ra or (0, 360), dec or (-90, 90)
        _check([self.west, self.east], [self.south, self.north])
        if self.south > self.north:
            raise ValueError("dec goes from south to north")
        self.is_ring = self.east - self.west >= 360
        self.west, self.east = self.west % 360, self.east % 360
        if self.west == self.east and not self.is_ring:
            raise ValueError("ra goes from one angle to another. For all of them, leave it out")
        width = 360 if self.is_ring else (self.east - self.west) % 360
        # So far from the equator is it widest.
        nearest = 0 if self.south <= 0 <= self.north else min(abs(self.south), abs(self.north))
        self.size = float(np.radians(min(self.north - self.south, width * np.cos(np.radians(nearest)))))

    def may_touch(self, middles, radius):
        dec = np.degrees(np.arcsin(np.clip(middles[..., 2], -1, 1)))
        # The sine loses digits at the poles, and there a circle has all right ascensions anyway.
        room = np.degrees(radius) + 1e-6
        is_near = (dec >= self.south - room) & (dec <= self.north + room)
        if self.is_ring:
            return is_near
        narrow = np.hypot(middles[..., 0], middles[..., 1])
        # So many degrees of right ascension does a circle have to each side.
        reach = np.degrees(np.arcsin(np.minimum(np.sin(min(radius, np.pi / 2)) / np.maximum(narrow, 1e-300), 1)))
        ra = np.degrees(np.arctan2(middles[..., 1], middles[..., 0]))
        reach = np.where(np.sin(min(radius, np.pi / 2)) >= narrow, 360, reach + 1e-6)
        return is_near & ((ra - self.west + reach) % 360 <= (self.east - self.west) % 360 + 2 * reach)

    def has(self, ra, dec):
        ra, dec = np.asarray(ra, float) % 360, np.asarray(dec, float)
        found = (dec >= self.south) & (dec <= self.north)
        if self.is_ring:
            return found
        if self.west < self.east:
            return found & (ra >= self.west) & (ra <= self.east)
        return found & ((ra >= self.west) | (ra <= self.east))


class Polygon(Region):
    """What is within edges along great circles between `corners`, a list of (ra, dec) in degrees. It can have dents, but
    must not cross itself, and has to be in one half of the sky."""

    def __init__(self, corners):
        corners = np.asarray(corners, float)
        if corners.ndim != 2 or corners.shape[1] != 2 or len(corners) < 3:
            raise ValueError("a polygon is a list of at least three (ra, dec)")
        _check(*corners.T)
        self.corners = vectors(*corners.T)
        middle = self.corners.sum(0)
        middle /= max(np.linalg.norm(middle), 1e-300)
        if not (self.corners @ middle > 1e-6).all():
            raise ValueError("a polygon has to be in one half of the sky")
        self.middle = middle
        self.size = float(distances(self.corners, middle).max())
        # In a plane that touches the sky in the middle, great circles are straight lines.
        side = np.cross(middle, np.eye(3)[np.abs(middle).argmin()])
        self.axes = np.stack([side / np.linalg.norm(side), np.cross(middle, side / np.linalg.norm(side))], -1)
        self.flat = self.corners @ self.axes / (self.corners @ middle)[:, None]
        area = np.sum(self.flat * np.roll(self.flat, -1, 0)[:, ::-1] * [1, -1])
        if abs(area) < 1e-24:
            raise ValueError("the polygon has no area")

    def _has(self, places):
        found = np.zeros(places.shape[:-1], bool)
        depth = places @ self.middle
        is_front = depth > 1e-9
        x, y = np.moveaxis(places[is_front] @ self.axes / depth[is_front][:, None], -1, 0)
        crossed = np.zeros(len(x), bool)
        for (x1, y1), (x2, y2) in zip(self.flat, np.roll(self.flat, -1, 0)):
            if y1 != y2:
                crossed ^= ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
        found[is_front] = crossed
        return found

    def may_touch(self, middles, radius):
        found = self._has(middles)
        for one, other in zip(self.corners, np.roll(self.corners, -1, 0)):
            normal = np.cross(one, other)
            length = np.linalg.norm(normal)
            found |= distances(middles, one) <= radius
            if length > 0:
                normal /= length
                is_beside = (middles @ np.cross(normal, one) >= 0) & (middles @ np.cross(other, normal) >= 0)
                found |= is_beside & (np.arcsin(np.minimum(np.abs(middles @ normal), 1)) <= radius)
        return found

    def has(self, ra, dec):
        return self._has(vectors(ra, dec))


class Ranges(Region):
    """Pixels of HEALPix, such as those of a MOC."""

    def __init__(self, ranges):
        self.all = either(np.asarray(ranges).astype(np.int64).reshape(-1, 2))

    def touches(self, orders, pixels):
        shifts = 2 * (FINEST - orders)
        return touched(self.all, pixels << shifts, pixels + 1 << shifts)

    def ranges(self, order, pixel):
        return common(self.all, ranges_of(order, [pixel]))

    def has(self, ra, dec):
        return within(self.all, pixels(FINEST, ra, dec).numpy())


def _check(ra, dec):
    if not np.isfinite(ra).all() or not (np.abs(dec) <= 90).all():
        raise ValueError("ra and dec are in degrees, and dec is between -90 and 90")

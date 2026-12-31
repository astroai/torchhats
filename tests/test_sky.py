import numpy as np
import pytest
import torch
from cdshealpix.nested import lonlat_to_healpix, neighbours

import torchhats
from torchhats import _sky

astropy = pytest.importorskip("astropy.coordinates")


def random_places(random, count):
    ra, dec = random.uniform(0, 360, count), np.degrees(np.arcsin(random.uniform(-1, 1, count)))
    dec[: count // 10] = 90 - 10 ** random.uniform(-12, 0, count // 10)
    dec[count // 10 : count // 5] *= -1
    ra[::7], dec[::11] = random.integers(0, 9, len(ra[::7])) * 45.0, random.integers(-2, 3, len(dec[::11])) * 45.0
    return ra, dec


def known_pixels(order, ra, dec):
    found = lonlat_to_healpix(astropy.Longitude(ra, unit="deg"), astropy.Latitude(dec, unit="deg"), order)
    return found.astype(np.int64)


@pytest.mark.parametrize("order", [0, 1, 5, 12, 20, 29])
def test_pixels(order):
    ra, dec = random_places(np.random.default_rng(order), 50_000)
    # Four pixels meet at these places. Ours is the one that the HEALPix library has, and cdshealpix has another one.
    is_corner = (dec == 0) & (ra % 45 == 0)
    ra, dec = ra[~is_corner], dec[~is_corner]
    assert np.array_equal(torchhats.pixels(order, ra, dec).numpy(), known_pixels(order, ra, dec))


def test_pixels_of_other_numbers():
    assert torchhats.pixels(29, 10.684708, 41.26875).item() == known_pixels(29, [10.684708], [41.26875])[0]
    assert torchhats.pixels(3, -350, 5).item() == torchhats.pixels(3, 10, 5).item()
    assert torchhats.pixels(0, torch.zeros(2, 3), torch.zeros(2, 3)).shape == (2, 3)
    with pytest.raises(ValueError, match="orders from 0 to 29"):
        torchhats.pixels(30, 0, 0)


@pytest.mark.parametrize("order", [0, 1, 4, 29])
def test_neighbours(order):
    random = np.random.default_rng(1)
    every = np.arange(12 << 2 * order) if order < 5 else random.integers(0, 12 << 2 * order, 300)
    for pixel in every[:: max(len(every) // 300, 1)]:
        known = neighbours(np.array([pixel]), order).astype(np.int64).ravel()
        assert _sky.with_neighbours(order, [pixel]).tolist() == np.unique(np.append(known[known >= 0], pixel)).tolist()


def test_a_circle_is_within_the_neighbours():
    """`order_for` says how fine pixels can be, so that a circle does not go over those next to its own."""
    random = np.random.default_rng(2)
    for radius in (0.4, 0.1, 0.01, 1e-5):
        ra, dec = random_places(random, 500)
        order = _sky.order_for(radius)
        places = _sky.vectors(ra, dec)
        side = np.cross(places, random.normal(size=places.shape))
        side /= np.linalg.norm(side, axis=1)[:, None]
        x, y, z = (places * np.cos(radius) + side * np.sin(radius)).T
        there = torchhats.pixels(order, np.degrees(np.arctan2(y, x)), np.degrees(np.arctan2(z, np.hypot(x, y))))
        for here, other in zip(torchhats.pixels(order, ra, dec).tolist(), there.tolist()):
            assert other in _sky.with_neighbours(order, [here])


def regions(random):
    ra, dec = random.uniform(0, 360), np.degrees(np.arcsin(random.uniform(-1, 1)))
    size = 10 ** random.uniform(-5, 1.7)
    yield _sky.Cone(ra, dec, size)
    yield _sky.Cone(ra, 90, size)
    width = min(size / max(np.cos(np.radians(dec)), 1e-3), 359)
    yield _sky.Box((ra, ra + width), (max(dec - size, -90), min(dec + size, 90)))
    yield _sky.Box((ra, ra + width), (90 - size, 90))
    yield _sky.Box(None, (max(dec - size, -90), dec))
    # A star with dents, around any place.
    middle = _sky.vectors(ra, dec)
    east = np.cross([0, 0, 1], middle) / np.linalg.norm(np.cross([0, 0, 1], middle))
    angles = np.sort(random.uniform(0, 2 * np.pi, 7))
    angles = np.append(angles, np.linspace(0, 2 * np.pi, 4)[:3])
    angles.sort()
    far = np.radians(size) * random.uniform(0.1, 1, len(angles))
    directions = np.cos(angles)[:, None] * east + np.sin(angles)[:, None] * np.cross(middle, east)
    x, y, z = (np.cos(far)[:, None] * middle + np.sin(far)[:, None] * directions).T
    yield _sky.Polygon(np.degrees([np.arctan2(y, x), np.arctan2(z, np.hypot(x, y))]).T)


@pytest.mark.parametrize("seed", range(4))
def test_no_region_lacks_a_pixel(seed):
    """Every place in a region is in the pixels that are read for it, of each file, and in those that `touches` has."""
    random = np.random.default_rng(seed)
    some = 0
    for _ in range(5):
        for region in regions(random):
            # Places around the middle of the region, about as far as it goes.
            middle = getattr(region, "center", getattr(region, "middle", None))
            if middle is None:
                width = 360 if region.is_ring else (region.east - region.west) % 360
                ra = region.west + random.uniform(-0.1, 1.1, 3000) * width
                dec = region.south + random.uniform(-0.1, 1.1, 3000) * (region.north - region.south)
                ra, dec = ra % 360, dec.clip(-90, 90)
            else:
                places = middle + random.normal(size=(3000, 3)) * region.size / 2
                x, y, z = places.T
                ra, dec = np.degrees(np.arctan2(y, x)), np.degrees(np.arctan2(z, np.hypot(x, y)))
            is_in = region.has(ra, dec)
            some += is_in.sum()
            finest = torchhats.pixels(29, ra, dec).numpy()[is_in]
            order = int(random.integers(0, 8))
            for pixel in np.unique(finest >> 2 * (29 - order))[:20]:
                ranges = region.ranges(order, int(pixel))
                mine = finest[finest >> 2 * (29 - order) == pixel]
                assert _sky.within(ranges, mine).all()
                assert (np.diff(ranges.ravel()) > 0).all()
                assert region.touches(np.array([order]), np.array([pixel])).all()
    assert some > 20_000


def test_regions_are_not_much_too_large():
    """Files far away are not opened: the pixels of a region have about its area."""
    pixels = np.arange(12 << 2 * 6)
    orders = np.full(len(pixels), 6)
    for region, area in (
        (_sky.Cone(10, 80, 10), 2 * np.pi * (1 - np.cos(np.radians(10)))),
        (_sky.Box((350, 20), (-10, 10)), np.radians(30) * 2 * np.sin(np.radians(10))),
        (_sky.Box(None, (80, 90)), 2 * np.pi * (1 - np.sin(np.radians(80)))),
        (_sky.Polygon([(0, 0), (90, 0), (45, 80)]), None),
    ):
        found = region.touches(orders, pixels).sum() * 4 * np.pi / len(pixels)
        if area is None:
            x, y = _sky.vectors([0, 90], [0, 0]), _sky.vectors(45, 80)
            area = 2 * np.arctan2(x[0] @ np.cross(x[1], y), 1 + x[0] @ x[1] + x[1] @ y + y @ x[0])
        assert area <= found < 1.35 * area
        # The edge of what is read in a file is finer.
        fine = [region.ranges(2, pixel) for pixel in range(12 << 4)]
        assert area <= sum(np.diff(ranges).sum() for ranges in fine) * 4 * np.pi / (12 << 58) < 1.3 * area


def test_polygons_and_boxes_are_as_others_have_them():
    mocpy = pytest.importorskip("mocpy")
    random = np.random.default_rng(3)
    ra, dec = random.uniform(140, 160, 20_000), random.uniform(20, 40, 20_000)
    corners = [(145, 25), (156, 24), (150, 30), (155, 38), (146, 36)]
    lon, lat = (astropy.SkyCoord(corners, unit="deg").ra, astropy.SkyCoord(corners, unit="deg").dec)
    moc = mocpy.MOC.from_polygon(lon, lat, max_depth=12)
    known = moc.contains_lonlat(astropy.Longitude(ra, unit="deg"), astropy.Latitude(dec, unit="deg"))
    mine = _sky.Polygon(corners).has(ra, dec)
    # Pixels of the MOC along its edges go beyond them.
    assert not (mine & ~known).any() and (known & ~mine).sum() < 60 and 2000 < mine.sum() < 10_000
    # The other way round, and with the middle elsewhere.
    assert np.array_equal(_sky.Polygon(corners[::-1]).has(ra, dec), mine)
    assert np.array_equal(
        _sky.Box((145, 150), (25, 30)).has(ra, dec), (ra >= 145) & (ra <= 150) & (dec >= 25) & (dec <= 30)
    )
    assert (
        _sky.Box((350, 10)).has([355, 5, 180, -5, 365, 350, 10], [0] * 7).tolist() == [True, True, False] + [True] * 4
    )


def test_what_is_around_pixels():
    """`around` has all places that are near enough to a pixel, and not many more."""
    random = np.random.default_rng(5)
    for order, radius in ((0, 1e-3), (2, 1e-2), (3, 0.3), (5, 1e-6), (9, 1e-7), (29, 1e-3)):
        pixels = random.integers(0, 12 << 2 * order, 3)
        size = 1 << 58 - 2 * order
        inside = [some * size + random.integers(0, size, 3000) for some in pixels]
        places = _sky.centers(29, np.concatenate(inside))
        places = places + random.normal(size=places.shape) * radius / 3
        near = places[np.linalg.norm(places - _sky.centers(29, np.concatenate(inside)), axis=1) < radius]
        x, y, z = near.T
        finest = torchhats.pixels(29, np.degrees(np.arctan2(y, x)), np.degrees(np.arctan2(z, np.hypot(x, y)))).numpy()
        for more in ({}, {"finest": order + 3}):
            found = _sky.around(order, pixels, radius, **more)
            assert _sky.within(found, finest).all() and (np.diff(found.ravel()) > 0).all()
            assert _sky.within(found, np.concatenate(inside)).all()


def test_cells():
    random = np.random.default_rng(6)
    for order in (0, 3, 29):
        cells = np.unique(random.integers(0, 12 << 2 * order, 5))
        ranges = _sky.ranges_of(order, cells)
        assert _sky.cells_of(order, ranges).tolist() == cells.tolist()
        larger = max(order - 2, 0)
        assert _sky.cells_of(larger, ranges).tolist() == np.unique(cells >> 2 * (order - larger)).tolist()


def test_wrong_regions():
    for wrong in (
        lambda: _sky.Cone(0, 91, 1),
        lambda: _sky.Cone(np.nan, 0, 1),
        lambda: _sky.Cone(0, 0, -1),
        lambda: _sky.Box((1, 1), (0, 1)),
        lambda: _sky.Box(None, (1, 0)),
        lambda: _sky.Polygon([(0, 0), (1, 1)]),
        lambda: _sky.Polygon([(0, 0)] * 3),
        lambda: _sky.Polygon([(0, 0), (120, 0), (240, 0)]),
    ):
        with pytest.raises(ValueError):
            wrong()


def test_ranges():
    """The sums of ranges are as those of sets."""
    random = np.random.default_rng(4)
    for _ in range(300):
        sets, made = [], []
        for _ in range(2):
            starts = np.sort(random.integers(0, 60, random.integers(0, 8)))
            made.append(_sky.united(starts, starts + random.integers(1, 9, len(starts))))
            sets.append({i for start, stop in made[-1] for i in range(start, stop)})
            assert (np.diff(made[-1].ravel()) > 0).all()
        every = np.arange(80)
        for ranges, wanted in (
            (_sky.common(*made), sets[0] & sets[1]),
            (_sky.without(*made), sets[0] - sets[1]),
        ):
            assert {i for start, stop in ranges for i in range(start, stop)} == wanted
            assert set(every[_sky.within(ranges, every)].tolist()) == wanted

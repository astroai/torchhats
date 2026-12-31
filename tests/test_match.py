import numpy as np
import pytest
import torch

import torchhats
from torchhats import _sky

ARCSEC = np.pi / 180 / 3600


def places(random, count, around=None, size=None):
    if around is None:
        return random.uniform(0, 360, count), np.degrees(np.arcsin(random.uniform(-1, 1, count)))
    x, y, z = (_sky.vectors(*around) + random.normal(size=(count, 3)) * size).T
    return np.degrees(np.arctan2(y, x)), np.degrees(np.arctan2(z, np.hypot(x, y)))


def known(here, there, arcsec, neighbours, beyond):
    """All pairs, with the nearest ones first."""
    far = _sky.distances(_sky.vectors(*here)[:, None], _sky.vectors(*there)[None]) / ARCSEC
    order = np.argsort(far, axis=1, kind="stable")
    found = []
    for i, some in enumerate(order):
        some = some[(far[i, some] <= arcsec) & ((far[i, some] > beyond) | (beyond == 0))][:neighbours]
        found += [(i, j, far[i, j]) for j in some]
    return found


@pytest.mark.parametrize("neighbours", [1, 3, None])
def test_all_pairs_are_found(neighbours):
    random = np.random.default_rng(0)
    for around, size, arcsec, beyond in (
        *(((10, 20), 1e-5, 1.0, 0), ((0, 90), 1e-4, 10.0, 0), ((0, -90), 1e-4, 10.0, 5.0)),
        *(((0, 0), 1e-3, 100.0, 10.0), ((359.9999, 1), 1e-2, 1000.0, 0), (None, None, 3600.0 * 20, 0)),
        *((None, None, 3600.0 * 100, 3600.0 * 90), (None, None, 3600.0 * 180, 0)),
    ):
        here, there = places(random, 300, around, size), places(random, 250, around, size)
        found = torchhats.match(*here, *there, arcsec, neighbours=neighbours, beyond=beyond)
        wanted = known(here, there, arcsec, neighbours, beyond)
        assert len(wanted) > 50
        assert list(zip(found.left.tolist(), found.right.tolist())) == [one[:2] for one in wanted]
        assert np.allclose(found.arcsec, [one[2] for one in wanted], rtol=1e-9, atol=1e-9)


def test_many_places():
    spatial = pytest.importorskip("scipy.spatial")
    random = np.random.default_rng(1)
    here, there = places(random, 100_000, (150, 30), 0.01), places(random, 200_000, (150, 30), 0.01)
    found = torchhats.match(*here, *there, 5.0)
    far, right = spatial.cKDTree(_sky.vectors(*there)).query(_sky.vectors(*here), distance_upper_bound=5 * ARCSEC)
    is_there = np.isfinite(far)
    assert np.array_equal(found.left, np.flatnonzero(is_there)) and np.array_equal(found.right, right[is_there])
    assert np.allclose(found.arcsec, far[is_there] / ARCSEC, rtol=1e-6)


def test_places_that_are_none():
    """A star without a place has no neighbours, and nobody else has it as one."""
    ra, dec = [10.0, float("nan"), 30.0, 40.0], [0.0, 0.0, float("inf"), 0.0]
    assert torchhats.match(ra, dec, ra, dec).left.tolist() == [0, 3] == torchhats.match(ra, dec, ra, dec).right.tolist()
    for one, other in (([], [1.0]), ([1.0], []), ([], [])):
        assert [len(some) for some in torchhats.match(one, one, other, other)] == [0, 0, 0]


def test_wrong_distances():
    for how in ({"arcsec": 0}, {"arcsec": 1, "beyond": 1}, {"arcsec": 1, "neighbours": 0}, {"arcsec": 1e9}):
        with pytest.raises(ValueError):
            torchhats.match([0], [0], [0], [0], **how)


def test_distances_have_all_digits():
    astropy = pytest.importorskip("astropy.coordinates")
    random = np.random.default_rng(2)
    here = places(random, 2000)
    there = here[0] + 10 ** random.uniform(-9, 2, 2000), (here[1] + 10 ** random.uniform(-9, 1, 2000)).clip(-90, 90)
    wanted = astropy.SkyCoord(*here, unit="deg").separation(astropy.SkyCoord(*there, unit="deg")).arcsec
    assert np.allclose(torchhats.separation(*here, *there), wanted, rtol=1e-9, atol=1e-9)


def test_gradients():
    random = np.random.default_rng(3)
    ra, dec = (torch.tensor(some, requires_grad=True) for some in places(random, 5, (30, 40), 1e-3))
    other = [torch.tensor(some) for some in places(random, 5, (30, 40), 1e-3)]
    how = lambda ra, dec: torchhats.separation(ra, dec, *other)  # noqa: E731
    assert torch.autograd.gradcheck(how, (ra, dec), eps=1e-7, atol=1e-2, rtol=1e-4)
    found = torchhats.match(ra, dec, *other, 3600.0)
    assert len(found.arcsec) == 5
    found.arcsec.sum().backward()
    # The same place has a slope of 0 and not NaN.
    ra.grad = None
    torchhats.separation(ra, dec, ra.detach(), dec.detach()).sum().backward()
    assert ra.grad.tolist() == [0.0] * 5

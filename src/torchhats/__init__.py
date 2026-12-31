"""Catalogs of the sky in Parquet and HATS as batches of tensors, with light curves.

>>> import torchhats
>>> catalog = torchhats.open("https://data.lsdb.io/hats/ztf_dr22")
>>> for batch in catalog.batches(4096, ["objectid", "hmjd", "mag"], shuffle=True):
...     batch["objectid"]                  # a tensor with 4096 numbers
...     mags, is_there = batch["mag"].padded(500)
>>> catalog.cone(ra=280.0, dec=-10.0, radius=0.1).read(["objectid", "objra", "objdec"])
>>> gaia = torchhats.open("https://data.lsdb.io/hats/gaia_dr3")
>>> gaia.crossmatch(catalog, "ztf", arcsec=1).batches(4096, ["source_id", "ztf.objectid", "ztf.mag"])
"""

from ._catalog import Batches, Catalog, open
from ._match import Matches, match, separation
from ._pairs import Pairs
from ._sky import pixels
from ._tensors import Batch, Ragged
from ._together import concat
from ._write import write

__all__ = [
    "Batch",
    "Batches",
    "Catalog",
    "Matches",
    "Pairs",
    "Ragged",
    "concat",
    "match",
    "open",
    "pixels",
    "separation",
    "write",
]

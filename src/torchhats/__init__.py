"""Catalogs of the sky in Parquet and HATS as batches of tensors, with light curves.

>>> import torchhats
>>> catalog = torchhats.open("https://data.lsdb.io/hats/ztf_dr22")
>>> for batch in catalog.batches(4096, ["objectid", "hmjd", "mag"], shuffle=True):
...     batch["objectid"]                  # a tensor with 4096 numbers
...     mags, is_there = batch["mag"].padded(500)
>>> catalog.cone(ra=280.0, dec=-10.0, radius=0.1).read(["objectid", "objra", "objdec"])
"""

from ._catalog import Batches, Catalog, open
from ._tensors import Batch, Ragged

__all__ = ["Batch", "Batches", "Catalog", "Ragged", "open"]

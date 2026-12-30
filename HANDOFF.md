# Handoff: torchhats

State on 29 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says what it does and
how to test it.

- **What it is.** Catalogs in HATS and Parquet as batches of tensors, with light curves as lists of different lengths. It
  is a thin layer of Python on pyarrow, and does not use bolide. It does not write.
- **State.** Its tests pass on Linux, and circles from Gaia DR3, Gaia DR4 and ZTF DR22 have the same ids as with lsdb. It is
  private, and not on PyPI.

## Open

1. Files of ZTF DR22 have all of their rows in one group of up to 2.4 GB. A few light curves of it from a server take
   minutes, because pyarrow reads a column of a group as a whole. A reader that uses the index of pages would help.
2. With `share=(rank, world_size)`, the GPUs get different numbers of batches. Whoever trains has to stop with the first
   one that has no more.
3. io-harness has no questions about it.

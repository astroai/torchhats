# Handoff: torchhats

State on 31 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says what it does and
how to test it.

- **What it is.** Catalogs in HATS and Parquet as batches of tensors, with light curves as lists of different lengths. It
  searches the sky, matches catalogs, and writes them. It is Python on pyarrow and PyTorch, and does not use bolide.
- **State.** Its tests pass on Linux. The questions of io-harness about HATS all have the right answer, and rows of Gaia
  DR3, Gaia DR4 and ZTF DR22 are those of LSDB 0.12. hats accepts the catalogs that it writes in its strict check. It is not
  on PyPI.
- **Where things are.** `_files` gets bytes, `_pages` finds single pages, `_read` has the rows of one part, `_catalog` has
  what users call and the batches, `_sky` has HEALPix and regions, `_match` finds neighbours, `_pairs` is crossmatch and join,
  `_write` writes, and `_tensors` makes tensors of Arrow.

## What one has to know

- pyarrow has no way to read single pages. `_pages` reads the index of pages itself and writes a small file of Parquet
  around the pages that it wants, which pyarrow then reads.
- A catalog of pairs has the parts of the first catalog. For each group of its rows, the second one is read around them. The
  margin is only used if it has all that is needed. The rows are the same with and without it, and a test checks that.
- Places are calculated with 64 bits, whatever type the file has. LSDB uses the type of the file, so its neighbours are
  others where that is float32, as in ZTF.
- `np.unique` of NumPy 2.3 and later is slow for many whole numbers, so there is `_sky.distinct`.

## Open

1. No test has run on a GPU. `device="cuda"` was tested as `device="meta"` only.
2. Files of ZTF DR22 have one group of rows and no index of pages, so a few of its light curves need whole columns, up to
   gigabytes. Only another way to write them would help.
3. LSDB can do some things that this cannot. The README has them. `concat` and `how="outer"` would be the next ones.
4. Lists of lists, such as the light curves of all neighbours of a star, are tables of Arrow only, and no tensors.

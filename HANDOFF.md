# Handoff: torchhats

State on 31 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says what it does and
how to test it.

- **What it is.** Catalogs in HATS and Parquet as batches of tensors, with light curves as lists of different lengths. It
  searches the sky, matches catalogs, and writes them. It is Python on pyarrow and PyTorch, and does not use bolide.
- **State.** Its tests pass on Linux, Macs and Windows. The questions of io-harness about HATS all have the right answer.
  A small circle of about 180 public catalogs was read, with up to 150 columns each, and compared with LSDB 0.12: those of
  data.lsdb.io, LIneA and CDS, and the Multimodal Universe on Hugging Face. hats accepts the catalogs that it writes in its
  strict check. It is not on PyPI.
- **Where things are.** `_files` gets bytes, `_pages` finds single pages, `_read` has the rows of one part, `_catalog` has
  what users call and the batches, `_sky` has HEALPix and regions, `_match` finds neighbours, `_pairs` is crossmatch, join and
  maps, `_together` is `concat`, `rename` and what `how="outer"` adds, `_write` writes, and `_tensors` makes tensors of Arrow.

## What one has to know

- pyarrow has no way to read single pages. `_pages` reads the index of pages itself and writes a small file of Parquet
  around the pages that it wants, which pyarrow then reads.
- A catalog of pairs has the parts of the first catalog. For each group of its rows, the second one is read around them. The
  margin is only used if it has all that is needed. The rows are the same with and without it, and a test checks that.
- Places are calculated with 64 bits, whatever type the file has. LSDB uses the type of the file, so its neighbours are
  others where that is float32, as in ZTF.
- The rows of `how="outer"` are the pairs of `how="left"` and, behind them, the rows of the second catalog that are in no
  pair. For the last ones, the first catalog is read around each group of the second one, and then all of the second one that
  these rows could have as neighbours. That reads things several times, so an outer match takes longer than a left one.
- Public catalogs are not as their standard says. Files of one catalog differ in "not null" (CDS), `_common_metadata` has
  the names of folders as columns (old ZTF at LIneA), columns have the type null (TIC), servers send whole files because they
  know no ranges (CDS; `hats:n=10000` in the address gives small files), and groups of rows have gigabytes of images without
  an index of pages (JWST in the Multimodal Universe). There is a test for each.
- Reading thousands of columns shows everything that takes the square of their number. `MMU_candels_wfc3` has 3808.
- Threads that make tensors wait for each other in Python. So `read` collects tables first, and makes the tensors of all rows
  once, with a thread for each column.
- `np.unique` of NumPy 2.3 and later is slow for many whole numbers, so there is `_sky.distinct`.

## Open

1. No test has run on a GPU. `device="cuda"` was tested as `device="meta"` only.
2. Files of ZTF DR22 have one group of rows and no index of pages, so a few of its light curves need whole columns, up to
   gigabytes from a server. They come in pieces, so that needs time and not memory. Only another way to write them would help.
3. Catalogs with a dozen small files take about 10 ms longer than with pyarrow's own dataset, which opens files in C++.
4. LSDB can do some things that this cannot. The README has them.
5. Rows of pairs and of an outer match have no numbers of their own, so they cannot be the second catalog of an outer match.
   Write them as a catalog first; the error says so.

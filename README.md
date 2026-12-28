# torchhats

Catalogs of the sky as batches of tensors for PyTorch, with light curves and spectra as lists of different lengths. It
reads [HATS](https://hats.readthedocs.io), which cuts a catalog into files of Parquet by pixels of the sky, and any other
files of Parquet. It is a thin layer of Python on pyarrow, and does not write files.

```python
import torchhats

catalog = torchhats.open("https://data.lsdb.io/hats/gaia_dr4_epoch_photometry")  # or a folder, "s3://…", "*.parquet"
catalog.schema  # the columns
columns = ["source_id", "ra", "dec", "lightcurve.g_obs_time", "lightcurve.g_flux"]

for batch in catalog.batches(4096, columns, shuffle=True, seed=1):
    batch["source_id"]  # a tensor
    curves = batch["lightcurve"]  # torchhats.Ragged
    curves.values["g_flux"], curves.offsets  # all numbers in a row, and where each curve begins
    curves[7]["g_flux"]  # one curve
    padded, is_there = curves.padded(200)  # {"g_obs_time": (4096, 200), "g_flux": (4096, 200)}
    curves.to_nested()  # nested tensors of PyTorch

catalog.cone(ra=200.3, dec=-47.2, radius=0.02).read(columns)  # degrees. Only files that can have such rows are opened
```

## Training

- `shuffle=True` takes the files in a random order, keeps `mix` groups of rows in memory (8 without it), and shuffles all
  of their rows. Each loop is another epoch with another order, and `set_epoch` starts at any of them again.
- `share=(rank, world_size)` gives each GPU files of its own. Those have different numbers of rows, so the GPUs get
  different numbers of batches: stop with the first one that has no more.
- One thread reads ahead, and pyarrow unpacks on all cores. Where that is not enough,
  `DataLoader(batches, batch_size=None, num_workers=4, multiprocessing_context="spawn")` works. `batch.to("cuda")` and
  `pin_memory` do too.
- `where=pyarrow.compute.field("ruwe") < 1.4` takes only some rows.

## Missing values

Floats are NaN where the file has no value. Whole numbers have nothing like that, so such a column is an error until
`fill={"column": -1}` says what to put there. `batch.valid("column")` says which numbers are in the file. Within lists,
`fill` takes the name `"lightcurve.g_flux"`. Days and times are whole numbers since 1970 in the unit of the file. Texts are
lists of `str`.

## Speed

On 4 threads of a 2.3 GHz Xeon, with the files in the memory of the system, in milliseconds:

| | pyarrow reads a table | batches of 4096 | in random order |
| --- | ---: | ---: | ---: |
| 726,621 stars of Gaia DR3, 8 columns | 26 | 126 | 180 |
| 144,360 light curves of Gaia DR4, 2.6 million epochs, 3 columns | 106 | 128 | 217 |

Circles on the sky from data.lsdb.io, once each, in seconds with the opening. The rows have the same ids:

| | lsdb 0.12 | torchhats |
| --- | ---: | ---: |
| 28 stars of Gaia DR3 | 7.9 | 1.6 |
| 1168 objects of ZTF DR22, without their curves | 11.7 | 2.7 |
| 72 light curves of Gaia DR4 | 40.9 | 3.4 |

Files of ZTF DR22 have all of their rows in one group, up to 750,000 with 2.4 GB, and pyarrow reads a column of a group as
a whole. So a few light curves of ZTF from a server take minutes, and shuffled batches of it need `mix=1` and much memory.

## What it leaves to others

lsdb matches catalogs with each other and has their margins and indexes. A circle here has the rows that are in it, and
needs no margin.

## Develop

    pip install -e '.[test]' && pytest && ruff check . && ruff format --check .

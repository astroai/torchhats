# torchhats

Catalogs of the sky as batches of tensors for PyTorch, JAX and NumPy, with light curves and spectra as lists of different
lengths. It reads and writes [HATS](https://hats.readthedocs.io), which cuts a catalog into files of Parquet by pixels of
the sky, and reads any other files of Parquet. It searches places on the sky, and matches catalogs with each other. It is
written in Python on pyarrow and PyTorch, with nothing to compile.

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
    curves.reduce("mean")["g_flux"]  # one number for each curve, with gradients
    curves.to_nested()  # nested tensors of PyTorch

catalog.cone(ra=200.3, dec=-47.2, radius=0.02).read(columns)  # all of these rows as one batch
```

`read` gives one batch, `table` one table of Arrow for pandas or polars, and `batches` a loop. Images and spectra are
one tensor if the files say that they have a fixed size. Others are a `Ragged`, and lists of lists are one within another.
`stacked()` makes a tensor of these if all have the same size.

## Some of the rows

Each of these gives a catalog again, so they can follow each other. Files, groups of rows and pages that cannot have such a
row are not read.

```python
import pyarrow.compute as pc

catalog.cone(ra, dec, radius)  # degrees
catalog.box(ra=(350, 10), dec=(-5, 5))
catalog.polygon([(10, 0), (20, 0), (15, 8)])  # edges along great circles, also with dents
catalog.moc(moc)  # a mocpy.MOC, or ranges of pixels
catalog.pixels(5, [1200, 1201])  # HEALPix. torchhats.pixels(order, ra, dec) has the numbers
catalog.where(pc.field("ruwe") < 1.4)
catalog.find("source_id", [5870536848431465216])  # with the index of a collection
catalog[:10]  # the first ten files
```

`count()` says how many rows there are, and `statistics()` has the least and largest value of each column, from the ends of
the files. If the files have an index of their pages, as those of Gaia do, a few light curves are a few small requests to a
server, and not a column of gigabytes.

## Two catalogs

```python
gaia = torchhats.open("https://data.lsdb.io/hats/gaia_dr3")
ztf = torchhats.open("https://data.lsdb.io/hats/ztf_dr22")
pairs = gaia.cone(150, 30, 0.1).crossmatch(ztf, "ztf", arcsec=1)
pairs.read(["source_id", "bp_rp", "ztf.objectid", "ztf.mag", "ztf._dist_arcsec"])
gaia.crossmatch(
    ztf, "ztf", arcsec=1, neighbours=None, lists=True
)  # each star once, with all of its objects as a Ragged
gaia.join(curves, "curves", on="source_id")  # rows with the same number, at about the same place
```

Pairs are a catalog too, with `batches`, `where`, `cone` and `crossmatch` with a third one. `how="left"` keeps rows without a
neighbour, and `how="outer"` those of the second catalog too. No pair is lost at the edges of files. The margin of a catalog
makes that faster, and is not needed.

```python
gaia.join(ztf, "ztf", through=link)  # pairs that an association catalog has
stars.extension("photometry")  # more columns, from an extension of the collection
stars.sample(dust, "dust")  # the values of a map at the places of the stars

both = torchhats.concat([gaia, ztf.rename({"objectid": "source_id", "objra": "ra", "objdec": "dec"})])
both.batches(4096, ["source_id", "ra", "dec", "bp_rp"], shuffle=True)  # rows of both. Those of ZTF lack bp_rp
```

`torchhats.match(ra, dec, other_ra, other_dec, arcsec)` does the same for tensors on any device, and
`torchhats.separation` has the angle between places, with gradients.

## Training

- `shuffle=True` takes the files in a random order, keeps `mix` groups of rows in memory (8 without it), and shuffles all
  of their rows. Each loop is another epoch with another order, and `set_epoch` starts at any of them again.
- `share=(rank, world_size)` gives each GPU files of its own. `even=True` gives all of them the same number of rows, and
  `steps=1000` the same number of batches, whatever the catalog has. Without these, stop with the first GPU that has no
  more.
- `torchhats.open(path, device="cuda")` sends each batch there. `library="jax"` and `library="numpy"` give arrays of these.
  JAX needs `jax_enable_x64` for columns with 64 bits, and it is an error without it.
- Some threads read ahead. Where that is not enough,
  `DataLoader(batches, batch_size=None, num_workers=4, multiprocessing_context="spawn")` works.

## Missing values

Floats are NaN where the file has no value, and so is a column that has no value and no type. Whole numbers have nothing
like that, so such a column is an error until `fill={"column": -1}` says what to put there. `batch.valid("column")` says
which numbers are in the file. Within lists, `fill` takes the name `"lightcurve.g_flux"`. Days and times are whole numbers
since 1970 in the unit of the file. Texts are lists of `str`.

## Write

```python
torchhats.write("my_catalog", {"id": ids, "ra": ra, "dec": dec, "embedding": vectors, "curve": ragged}, index="id")
torchhats.write("brighter", (change(batch) for batch in catalog.batches(100_000)))  # does not need to fit in memory
torchhats.write("pairs", gaia.crossmatch(ztf, "ztf"))
```

It makes a collection with a margin and indexes, which LSDB and hats open too.

## Speed

With 4 cores of a 2.1 GHz Xeon, and the files in the memory of the system. Each time is the median of several runs after
the first one, in milliseconds. LSDB 0.12 finds the same rows, but not all of the same pairs:

| | LSDB | torchhats |
| --- | ---: | ---: |
| 2,057,032 stars of Gaia DR3, 8 columns, as tensors | 225 | 97 |
| the same in random order. LSDB gives whole files, and torchhats batches of 4096 | 388 | 343 |
| 962,130 light curves of Gaia DR4, as tensors | 627 | 349 |
| the same in random order | 1154 | 721 |
| a circle of 0.5° in Gaia DR3, 2523 stars | 154 | 31 |
| a box, 2792 stars | 145 | 17 |
| a polygon, 5495 stars | 158 | 38 |
| a MOC, 1301 stars | 180 | 12 |
| Gaia DR3 (2.1 million) and ZTF DR22 (3.0 million), nearest within 1″ | 681 | 523 |
| write 2,057,032 stars, with a margin | 5722 | 782 |

The first crossmatch in a process takes LSDB 9.3 s, because it compiles code then, and torchhats 1.0 s. LSDB calculates in
the type of the columns, and ZTF has its places with 32 bits, which are only good for some hundredths of an arcsecond. Of its
91,764 stars there, 7224 did not get the nearest object. torchhats calculates with 64 bits, and all of its 91,766 stars got
the one that a tree of SciPy finds.

Circles on the sky from data.lsdb.io, once each, in seconds with the opening. The rows have the same ids:

| | LSDB | torchhats |
| --- | ---: | ---: |
| 97 stars of Gaia DR3 | 7.6 | 1.4 to 2.6 |
| 858 objects of ZTF DR22, without their curves | 15.6 | 1.8 to 2.5 |
| 390 light curves of Gaia DR4 | 18.6 | 1.5 to 2.6 |

Files of ZTF DR22 have all of their rows in one group, up to 750,000 with 2.4 GB, and no index of pages. So a few light curves
need the columns from the start of the file up to their place. These come in pieces, which takes time and not much memory. For
shuffled batches, whole groups are in memory, so they need `mix=1`. Images of the Multimodal Universe are often such too.

## What LSDB does and this does not

[LSDB](https://docs.lsdb.io) spreads work over many machines with Dask, and has data frames of pandas. It writes Lance, draws
maps, and takes other algorithms for the crossmatch. A function for each file is a loop over `catalog[i].read()` here.

## Develop

    pip install -e '.[test]' && pytest -n 4 && ruff check . && ruff format --check .

`bench/compare.py` makes the first table above.

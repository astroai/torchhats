"""Times torchhats next to LSDB on real catalogs, and checks that both find the same rows.

    python bench/compare.py fetch data     # 3 GB from data.lsdb.io: Gaia DR3, light curves of Gaia DR4, and ZTF DR22
    python bench/compare.py read data      # or search, pairs, write

It needs `pip install lsdb mocpy scipy`. The first time is the median of several runs after the first one, and the
second one is that of the first run. The files are in the memory of the system by then.
"""

import logging
import sys
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import fsspec
import numpy as np
import torch

import torchhats

warnings.filterwarnings("ignore")
SERVER = "https://data.lsdb.io/hats"
RA, DEC = 150.0, 30.0
GAIA = ["source_id", "ra", "dec", "parallax", "pmra", "pmdec", "phot_g_mean_mag", "bp_rp"]
CURVES = ["source_id", "lightcurve.g_obs_time", "lightcurve.g_flux"]


def fetch(data):
    """The files around one place, and the margins of these files, as collections that LSDB can open too."""
    system = fsspec.filesystem("https")

    def get(name):
        place = data / name
        if not place.exists():
            place.parent.mkdir(parents=True, exist_ok=True)
            system.get_file(f"{SERVER}/{name}", f"{place}.part")
            Path(f"{place}.part").rename(place)

    for name, radius in (("gaia_dr3", 3.0), ("gaia_dr4_epoch_photometry", 2.5), ("ztf_dr22", 1.6)):
        catalog = torchhats.open(f"{SERVER}/{name}")
        about = catalog.properties
        main, margin = about["hats_primary_table_url"], about["default_margin"]
        parts = [(part.order, part.pixel) for part in catalog.cone(RA, DEC, radius).parts]
        names = []
        for folder in (main, margin):
            names += [f"{name}/{folder}/hats.properties", f"{name}/{folder}/dataset/_common_metadata"]
            for order, pixel in parts:
                names.append(
                    f"{name}/{folder}/dataset/Norder={order}/Dir={pixel // 10000 * 10000}/Npix={pixel}.parquet"
                )
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(get, names))
        for folder in (main, margin):
            rows = "".join(f"{order},{pixel}\n" for order, pixel in parts)
            (data / name / folder / "partition_info.csv").write_text(f"Norder,Npix\n{rows}")
        text = f"#HATS Collection\nobs_collection={name}\nhats_primary_table_url={main}\n"
        text += f"all_margins={margin}\ndefault_margin={margin}\n"
        (data / name / "collection.properties").write_text(text)


def timed(name, work, runs=6):
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        found = work()
        times.append(time.perf_counter() - start)
    # Some libraries compile code when they run for the first time.
    print(f"| {name} | {np.median(times[1:]) * 1000:.0f} ms | {times[0] * 1000:.0f} ms |", flush=True)
    return found


def lsdb_opened(place, columns=None, **how):
    import dask
    import lsdb

    # Threads are faster than processes here, because nothing has to go from one to another.
    dask.config.set(scheduler="threads")
    return lsdb.open_catalog(place, columns=columns, **how)


def computed(catalog):
    return catalog.compute(progress_bar=False)


def tensors(frame):
    """What a model needs: each column in one piece."""
    made = {}
    for name in frame.columns:
        if name in frame.nested_columns:
            flat = frame[name].nest.to_flat()
            made |= {f"{name}.{part}": torch.from_numpy(flat[part].to_numpy("f8", na_value=np.nan)) for part in flat}
            made[f"{name}.lengths"] = torch.from_numpy(np.asarray(frame[name].array.list_lengths))
        else:
            kind = "i8" if name == "source_id" else "f8"
            made[name] = torch.from_numpy(frame[name].to_numpy(kind, na_value=np.nan, copy=True))
    return made


def same(name, mine, theirs):
    mine, theirs = np.sort(np.asarray(mine)), np.sort(np.asarray(theirs))
    verdict = "the same" if np.array_equal(mine, theirs) else "NOT the same"
    print(f"{name}: {len(mine)} rows, {verdict} as in LSDB", flush=True)


def read(data):
    from lsdb.streams import CatalogStream

    for place, columns, what in (
        (data / "gaia_dr3", GAIA, "8 columns of Gaia DR3"),
        (data / "gaia_dr4_epoch_photometry", CURVES, "light curves of Gaia DR4"),
    ):

        def streamed(place=place, columns=columns):
            return sum(map(len, CatalogStream(lsdb_opened(place, columns), partitions_per_chunk=2)))

        def batches(place=place, columns=columns, **how):
            return sum(batch.rows for batch in torchhats.open(place).batches(4096, columns, **how))

        opened = torchhats.open
        mine = timed(f"{what}, all rows as tensors", lambda: opened(place).read(columns))  # noqa: B023
        timed(f"{what}, as a table of Arrow", lambda: opened(place).table(columns))  # noqa: B023
        theirs = timed(f"{what}, LSDB, all rows as a data frame", lambda: computed(lsdb_opened(place, columns)))  # noqa: B023
        same(what, mine["source_id"], theirs["source_id"])
        timed(f"{what}, LSDB, and then as tensors", lambda: tensors(computed(lsdb_opened(place, columns))))  # noqa: B023
        timed(f"{what}, batches of 4096", batches)
        timed(f"{what}, batches of 4096, shuffled", lambda: batches(shuffle=True))
        timed(f"{what}, LSDB, shuffled parts", streamed, 4)


def search(data):
    import mocpy

    place = data / "gaia_dr3"
    # LSDB only takes polygons without dents.
    corners = [(149.2, 29.4), (150.9, 29.3), (151.0, 30.6), (149.4, 30.5)]
    region = torchhats.open(place).cone(RA, DEC, 0.5).read(["ra", "dec"])
    moc = mocpy.MOC.from_healpix_cells(torchhats.pixels(8, region["ra"], region["dec"]).unique().numpy()[::3], 8, 8)
    for name, mine, theirs in (
        ("cone of 0.02°", lambda c: c.cone(RA, DEC, 0.02), lambda c: c.cone_search(RA, DEC, 72)),
        ("cone of 0.5°", lambda c: c.cone(RA, DEC, 0.5), lambda c: c.cone_search(RA, DEC, 1800)),
        ("box", lambda c: c.box((149.5, 150.5), (29.5, 30.5)), lambda c: c.box_search((149.5, 150.5), (29.5, 30.5))),
        ("polygon", lambda c: c.polygon(corners), lambda c: c.polygon_search(corners)),
        ("MOC", lambda c: c.moc(moc), lambda c: c.moc_search(moc)),
    ):
        one = timed(name, lambda: mine(torchhats.open(place)).read(GAIA))  # noqa: B023
        other = timed(f"{name}, LSDB", lambda: computed(theirs(lsdb_opened(place, GAIA))))  # noqa: B023
        same(name, one["source_id"], other["source_id"])


def pairs(data):
    from scipy.spatial import cKDTree

    columns = ["objectid", "objra", "objdec", "nepochs"]

    def mine():
        ztf = torchhats.open(data / "ztf_dr22")
        pairs = torchhats.open(data / "gaia_dr3").crossmatch(ztf, "ztf", 1)
        return pairs.read(["source_id", "ra", "dec", "ztf.objectid", "ztf.nepochs", "ztf._dist_arcsec"])

    def theirs():
        gaia = lsdb_opened(data / "gaia_dr3", GAIA[:3])
        ztf = lsdb_opened(data / "ztf_dr22", columns)
        return computed(gaia.crossmatch(ztf, radius_arcsec=1, n_neighbors=1, suffixes=("", "_ztf")))

    one, other = timed("Gaia DR3 and ZTF DR22, 1 arcsecond", mine), timed("the same, LSDB", theirs)
    found = {name: one[name].numpy() for name in one}
    known = dict(zip(other["source_id"], other["objectid_ztf"]))
    both = [(b, known[a]) for a, b in zip(found["source_id"], found["ztf.objectid"]) if a in known]
    print(
        f"{len(one['ra'])} pairs, LSDB {len(other)}. Of {len(both)} stars in both, {sum(a != b for a, b in both)} differ"
    )
    # Who is right: a search in a tree with 64 bits, over all rows at once.
    ztf = torchhats.open(data / "ztf_dr22").table(columns[:3])
    ztf_ra, ztf_dec = (ztf[name].to_numpy().astype("f8") for name in columns[1:3])
    stars = torchhats.open(data / "gaia_dr3").table(GAIA[:3])
    here, there = (_vectors(*some) for some in ((stars["ra"], stars["dec"]), (ztf_ra, ztf_dec)))
    far, _ = cKDTree(there).query(here, distance_upper_bound=2 * np.sin(np.radians(1 / 3600) / 2))
    nearest = dict(zip(stars["source_id"].to_numpy(), np.degrees(2 * np.arcsin(far / 2)) * 3600))
    order = np.argsort(ztf["objectid"].to_numpy())
    numbers, there = ztf["objectid"].to_numpy()[order], there[order]
    for name, ids, objects, ra, dec in (
        ("torchhats", found["source_id"], found["ztf.objectid"], found["ra"], found["dec"]),
        ("LSDB", *(other[column].to_numpy() for column in ("source_id", "objectid_ztf", "ra", "dec"))),
    ):
        chosen = np.linalg.norm(_vectors(ra, dec) - there[np.searchsorted(numbers, objects)], axis=1)
        chosen = np.degrees(2 * np.arcsin(chosen / 2)) * 3600
        best = np.array([nearest[one] for one in ids])
        is_there = np.isfinite(best)
        farther = (chosen[is_there] > best[is_there] + 1e-7).sum()
        print(f"{name}: {farther} of {len(ids)} stars did not get the nearest object")
    print(f"the tree: {np.isfinite(far).sum()} stars have an object")


def _vectors(ra, dec):
    ra, dec = np.radians(np.asarray(ra)), np.radians(np.asarray(dec))
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def write(data):
    rows = torchhats.open(data / "gaia_dr3").table(GAIA)
    frame = rows.to_pandas()

    def mine():
        with tempfile.TemporaryDirectory() as folder:
            return torchhats.write(f"{folder}/a", rows, size=500_000).count()

    def theirs():
        import lsdb

        with tempfile.TemporaryDirectory() as folder:
            made = lsdb.from_dataframe(
                frame, ra_column="ra", dec_column="dec", margin_threshold=10, partition_rows=500_000
            )
            made.write_catalog(f"{folder}/a", catalog_name="a", overwrite=True, progress_bar=False)

    timed(f"write {len(frame)} rows, with a margin", mine, 4)
    timed("the same, LSDB", theirs, 4)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("fetch", "read", "search", "pairs", "write"):
        sys.exit(__doc__)
    logging.disable(logging.WARNING)
    if sys.argv[1] != "fetch":
        print(", ".join(f"{name} {version(name)}" for name in ("torchhats", "torch", "pyarrow", "lsdb", "hats")))
    globals()[sys.argv[1]](Path(sys.argv[2]))

"""
04 - Inspect the ESA WorldCereal 2021 tiles for Kenya (workflow step 3).

Nothing is changed or resampled here. We only look at the data and report:
  1. Metadata per tile: CRS, resolution, extent, data type, nodata, legend,
     season dates, compression and overviews.
  2. Coverage: how much of Kenya each AEZ tile covers, whether AEZ tiles
     overlap (double counting) or leave gaps (missing data).
  3. Class counts per county, at full 10 m resolution. The built-in overviews
     are NOT used for counting because they drop the 254 "no crop" class.
  4. Grid alignment between the maize and cropland tiles of the same AEZ
     (they have slightly different pixel sizes).
  5. A quick-look map built from the full-resolution counts.

Inputs : data/worldcereal/*.tif, data/worldcereal/WorldCereal_AEZ.geojson,
         data/gadm41_KEN/gadm41_KEN_0.shp and _1.shp (counties)
Outputs: outputs/tables/04_worldcereal_metadata.csv
         outputs/tables/04_worldcereal_coverage.csv
         outputs/tables/04_worldcereal_class_counts_county.csv
         outputs/tables/04_worldcereal_alignment.csv
         outputs/maps/04_worldcereal_quicklook.png
         outputs/04_inspection_worldcereal.md
         processed/04_blockcounts/*.npz  (block-level counts, reused for maps)
Runtime: roughly 5-15 min per tile (it reads every 10 m pixel inside Kenya).
"""
import importlib.util
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# PostGIS on this PC points PROJ/GDAL at older data files; use rasterio's own.
_rio = Path(importlib.util.find_spec("rasterio").origin).parent
os.environ["PROJ_LIB"] = os.environ["PROJ_DATA"] = str(_rio / "proj_data")
os.environ["GDAL_DATA"] = str(_rio / "gdal_data")

import geopandas as gpd  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
import shapely  # noqa: E402
from rasterio.features import rasterize  # noqa: E402
from rasterio.windows import Window, from_bounds  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WC_DIR = ROOT / "data/worldcereal"
TABLES, MAPS = ROOT / "outputs/tables", ROOT / "outputs/maps"
CACHE = ROOT / "processed/04_blockcounts"
NODATA = 255
N_WORKERS = max(1, min(6, (os.cpu_count() or 2) - 1))

EARTH_M_PER_DEG_LAT = 110_574.0
EARTH_M_PER_DEG_LON_EQ = 111_320.0


# ------------------------------------------------------------------ helpers
def parse_name(path):
    """36124_tc-maize-main_maize_2021-04-02_2021-12-17_classification.tif"""
    aez, season, product, start, end, _ = path.stem.split("_")
    return dict(aez=aez, season=season, product=product, start=start, end=end)


COUNTY_FILE = ROOT / "data/gadm41_KEN/gadm41_KEN_1.shp"


def load_counties(county_file=COUNTY_FILE, quiet=False):
    counties = gpd.read_file(county_file)
    counties = counties[["NAME_1", "geometry"]].rename(columns={"NAME_1": "county"})
    counties = counties.sort_values("county").reset_index(drop=True)
    counties["cid"] = np.arange(1, len(counties) + 1, dtype=np.uint8)  # 0 = outside Kenya
    invalid = (~counties.is_valid).sum()
    if invalid:
        if not quiet:
            print(f"  note: {invalid} county geometries invalid -> repaired with make_valid")
        counties["geometry"] = counties.geometry.make_valid()
    return counties


def metadata_row(path):
    with rasterio.open(path) as s:
        t = s.tags()
        return dict(file=path.name, **parse_name(path),
                    crs=s.crs.to_string(), res_x_deg=s.res[0], res_y_deg=s.res[1],
                    res_x_m_equator=s.res[0] * EARTH_M_PER_DEG_LON_EQ,
                    width=s.width, height=s.height,
                    left=s.bounds.left, bottom=s.bounds.bottom,
                    right=s.bounds.right, top=s.bounds.top,
                    dtype=s.dtypes[0], nodata=s.nodata, compress=s.compression.value if s.compression else None,
                    block=f"{s.block_shapes[0][0]}x{s.block_shapes[0][1]}",
                    overviews=",".join(map(str, s.overviews(1))),
                    legend=t.get("legend", "").replace("\n", " | "),
                    season_start_tag=t.get("start_date"), season_end_tag=t.get("end_date"),
                    product_version=t.get("product_version"))


# ------------------------------------------------------------------ counting
# Each worker process keeps its own open file and its own copy of the county
# shapes. (An earlier version used threads sharing one set of shapes; GEOS
# geometries are not thread-safe and the run crashed with a segfault.)
_W = {}


def _init_worker(path, county_file):
    counties = load_counties(county_file, quiet=True)
    _W["ds"] = rasterio.open(path)
    _W["geoms"] = list(counties.geometry)
    _W["cids"] = counties.cid.to_numpy()
    _W["tree"] = shapely.STRtree(_W["geoms"])


def _county_mask(win, transform, shape):
    """County id for every pixel of a block (0 = outside Kenya); None if no county."""
    geoms, cids = _W["geoms"], _W["cids"]
    box = shapely.box(*rasterio.windows.bounds(win, transform))
    hits = _W["tree"].query(box, predicate="intersects")
    if len(hits) == 0:
        return None
    if len(hits) == 1 and geoms[hits[0]].contains(box):
        return np.full(shape, cids[hits[0]], dtype=np.uint8)  # block fully inside one county
    return rasterize(((geoms[i], int(cids[i])) for i in hits), out_shape=shape,
                     transform=rasterio.windows.transform(win, transform),
                     fill=0, dtype="uint8")


def _count_block_row(task):
    """Count values per county for one row of blocks. Returns totals + per-block counts."""
    blocks = task
    s, n_c = _W["ds"], len(_W["cids"]) + 1
    total = np.zeros((n_c, 256), dtype=np.int64)
    row = np.zeros((len(blocks), 256), dtype=np.int64)
    for j, win in enumerate(blocks):
        cm = _county_mask(win, s.transform, (int(win.height), int(win.width)))
        if cm is None:
            continue
        a = s.read(1, window=win)
        # combined code: county id * 256 + pixel value -> one bincount per block
        counts = np.bincount((cm.astype(np.uint32) * 256 + a).ravel(),
                             minlength=256 * n_c).reshape(n_c, 256)
        total += counts
        row[j] = counts[1:].sum(0)  # Kenya pixels only
    return total, row


def count_tile(path, kenya_bounds, county_file):
    """Read a tile block by block inside Kenya and count pixel values per county."""
    with rasterio.open(path) as s:
        bw, bh = s.block_shapes[0][1], s.block_shapes[0][0]
        full = Window(0, 0, s.width, s.height)
        win = from_bounds(*kenya_bounds, s.transform).intersection(full)
        # snap to the internal block grid so every read is one compressed tile
        c0, r0 = int(win.col_off // bw), int(win.row_off // bh)
        c1 = int(np.ceil((win.col_off + win.width) / bw))
        r1 = int(np.ceil((win.row_off + win.height) / bh))
        tasks = [[Window(c * bw, r * bh, bw, bh).intersection(full) for c in range(c0, c1)]
                 for r in range(r0, r1)]
        transform, res = s.transform, s.res

    total, rows, t0 = None, [], time.time()
    with ProcessPoolExecutor(N_WORKERS, initializer=_init_worker,
                             initargs=(str(path), str(county_file))) as pool:
        for i, (t, row) in enumerate(pool.map(_count_block_row, tasks), 1):
            total = t if total is None else total + t
            rows.append(row)
            print(f"\r    block row {i}/{len(tasks)} ({time.time() - t0:.0f} s)", end="", flush=True)
    print()
    grid = np.stack(rows)  # (block rows, block cols, 256)
    left, top = transform * (c0 * bw, r0 * bh)
    extent = (left, left + (c1 - c0) * bw * res[0], top - (r1 - r0) * bh * res[1], top)
    return total, grid, extent


def pixel_area_ha(res, lat):
    return (res[0] * EARTH_M_PER_DEG_LON_EQ * np.cos(np.radians(lat))
            * res[1] * EARTH_M_PER_DEG_LAT) / 1e4


# ------------------------------------------------------------------ alignment
def alignment_rows(files, kenya_bounds):
    """For each AEZ, compare the maize grids with the cropland grid.
    Offset = how far (in metres) pixel centres of the two grids are apart at the
    NW and SE corners of Kenya; drift comes from the tiny pixel-size difference."""
    rows = []
    by_aez = {}
    for f in files:
        by_aez.setdefault(parse_name(f)["aez"], []).append(f)
    lon_w, lat_s, lon_e, lat_n = kenya_bounds
    for aez, fs in sorted(by_aez.items()):
        ref = [f for f in fs if parse_name(f)["product"] == "temporarycrops"][0]
        with rasterio.open(ref) as r:
            rt = r.transform
        for f in fs:
            if f == ref:
                continue
            with rasterio.open(f) as s:
                st = s.transform
            out = dict(aez=aez, file=f.name, reference=ref.name,
                       dres_x_m=(st.a - rt.a) * EARTH_M_PER_DEG_LON_EQ,
                       dres_y_m=(abs(st.e) - abs(rt.e)) * EARTH_M_PER_DEG_LAT)
            for tag, (lon, lat) in {"NW": (lon_w, lat_n), "SE": (lon_e, lat_s)}.items():
                # pixel containing this point in each grid -> its centre coordinate
                cs, rs = ~st * (lon, lat)
                cr, rr = ~rt * (lon, lat)
                xs, ys = st * (np.floor(cs) + 0.5, np.floor(rs) + 0.5)
                xr, yr = rt * (np.floor(cr) + 0.5, np.floor(rr) + 0.5)
                out[f"offset_{tag}_x_m"] = (xs - xr) * EARTH_M_PER_DEG_LON_EQ * np.cos(np.radians(lat))
                out[f"offset_{tag}_y_m"] = (ys - yr) * EARTH_M_PER_DEG_LAT
            rows.append(out)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main():
    for d in (TABLES, MAPS, CACHE):
        d.mkdir(parents=True, exist_ok=True)
    files = sorted(WC_DIR.glob("*_classification.tif"))
    print(f"{len(files)} WorldCereal tiles found")

    kenya = gpd.read_file(ROOT / "data/gadm41_KEN/gadm41_KEN_0.shp")
    counties = load_counties()
    kenya_bounds = tuple(kenya.total_bounds)
    aez = gpd.read_file(WC_DIR / "WorldCereal_AEZ.geojson")
    print(f"Kenya boundary CRS {kenya.crs}, counties {len(counties)}, AEZ CRS {aez.crs}")

    # 1. metadata
    meta = pd.DataFrame([metadata_row(f) for f in files])
    meta.to_csv(TABLES / "04_worldcereal_metadata.csv", index=False)

    # 2. AEZ coverage of Kenya (polygon level, equal-area CRS for areas)
    ea = "EPSG:6933"  # WGS 84 / NSIDC EASE-Grid 2.0 Global, equal-area
    k_ea = kenya.to_crs(ea).geometry.union_all()
    aez_k = aez[aez.aez_id.astype(str).isin(meta.aez.unique())].to_crs(ea)
    cov = pd.DataFrame([dict(aez=str(r.aez_id),
                             kenya_area_km2=r.geometry.intersection(k_ea).area / 1e6)
                        for r in aez_k.itertuples()])
    cov["share_of_kenya"] = cov.kenya_area_km2 / (k_ea.area / 1e6)
    geoms = list(aez_k.geometry.intersection(k_ea))
    overlap_km2 = sum(geoms[i].intersection(geoms[j]).area
                      for i in range(len(geoms)) for j in range(i + 1, len(geoms))) / 1e6
    gap_km2 = k_ea.difference(shapely.union_all(geoms)).area / 1e6
    cov.to_csv(TABLES / "04_worldcereal_coverage.csv", index=False)

    # 3. class counts per county at full resolution
    records, grids = [], {}
    for f in files:
        info = parse_name(f)
        cache = CACHE / f"{f.stem}.npz"
        if cache.exists():
            z = np.load(cache)
            total, grid, extent = z["total"], z["grid"], tuple(z["extent"])
            print(f"  {f.name}: using cached counts")
        else:
            print(f"  counting {f.name}")
            total, grid, extent = count_tile(f, kenya_bounds, COUNTY_FILE)
            np.savez_compressed(cache, total=total, grid=grid, extent=np.array(extent))
        grids[f.name] = (grid, extent)
        with rasterio.open(f) as s:
            res = s.res
        for cid in range(1, total.shape[0]):
            lat = counties.geometry[cid - 1].centroid.y
            for v in np.nonzero(total[cid])[0]:
                records.append(dict(file=f.name, **info, county=counties.county[cid - 1],
                                    value=int(v), pixels=int(total[cid, v]),
                                    area_ha=total[cid, v] * pixel_area_ha(res, lat)))
    counts = pd.DataFrame(records)
    counts.to_csv(TABLES / "04_worldcereal_class_counts_county.csv", index=False)

    # 4. grid alignment
    align = alignment_rows(files, kenya_bounds)
    align.to_csv(TABLES / "04_worldcereal_alignment.csv", index=False)

    # 5. quick-look map + summary
    quicklook(files, grids, kenya, counties)
    write_summary(meta, cov, overlap_km2, gap_km2, counts, align)
    print("\nDone. See outputs/04_inspection_worldcereal.md")


def quicklook(files, grids, kenya, counties):
    """Three panels at ~8.5 km (one 1024x1024 block = one cell), from full-res counts."""
    panels = [("temporarycrops", "tc-annual", "Temporary cropland\n(share of land pixels)"),
              ("maize", "tc-maize-main", "Maize, main season\n(share of cropland)"),
              ("maize", "tc-maize-second", "Maize, second season\n(share of cropland)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), constrained_layout=True)
    for ax, (product, season, title) in zip(axes, panels):
        im = None
        for f in files:
            info = parse_name(f)
            if info["product"] != product or info["season"] != season:
                continue
            g, extent = grids[f.name]
            with np.errstate(invalid="ignore", divide="ignore"):
                if product == "temporarycrops":
                    # legend is read from the file; values other than 255 are valid land
                    crop = g[..., 100].astype(float)
                    frac = crop / g[..., :255].sum(-1)
                else:
                    frac = g[..., 100] / (g[..., 100] + g[..., 0]).astype(float)
            frac[g[..., :255].sum(-1) == 0] = np.nan
            im = ax.imshow(frac, extent=extent, vmin=0, vmax=1, cmap="YlGn",
                           interpolation="nearest")
        counties.boundary.plot(ax=ax, color="grey", linewidth=0.3)
        kenya.boundary.plot(ax=ax, color="black", linewidth=0.8)
        b = kenya.total_bounds
        ax.set_xlim(b[0] - 0.2, b[2] + 0.2)
        ax.set_ylim(b[1] - 0.2, b[3] + 0.2)
        ax.set_title(title)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
    fig.colorbar(im, ax=axes, shrink=0.7, label="Fraction")
    fig.suptitle("ESA WorldCereal 2021 - Kenya quick look (~8.5 km cells from 10 m counts)")
    fig.savefig(MAPS / "04_worldcereal_quicklook.png", dpi=150)
    plt.close(fig)


def md_table(df, floatfmt=".3f"):
    """Minimal DataFrame -> Markdown table (avoids needing the tabulate package)."""
    def fmt(v):
        if isinstance(v, float):
            return format(v, floatfmt)
        return str(v)
    rows = ["| " + " | ".join(map(str, df.columns)) + " |",
            "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def write_summary(meta, cov, overlap_km2, gap_km2, counts, align):
    kenya_tot = (counts.groupby(["file", "aez", "season", "product", "value"])
                 [["pixels", "area_ha"]].sum().reset_index())
    lines = ["# 04 - WorldCereal inspection (Kenya)", "",
             "Generated by `analysis/04_inspect_worldcereal.py`. Nothing was modified.", "",
             "## 1. Metadata", "",
             md_table(meta[["file", "crs", "res_x_m_equator", "width", "height", "dtype",
                            "nodata", "season_start_tag", "season_end_tag", "legend"]]),
             "", "## 2. AEZ coverage of Kenya (polygon level)", "",
             md_table(cov, ".3f"), "",
             f"- Overlap between AEZs inside Kenya: **{overlap_km2:,.1f} km2**",
             f"- Kenya area not covered by any AEZ: **{gap_km2:,.1f} km2**", "",
             "## 3. Pixel values inside Kenya (full 10 m resolution)", "",
             md_table(kenya_tot, ",.0f"), "",
             "## 4. Grid alignment: maize vs cropland tile of the same AEZ", "",
             md_table(align.drop(columns=["reference"]), ".3f"), "",
             "## 5. Quick look", "", "![quicklook](maps/04_worldcereal_quicklook.png)", ""]
    (ROOT / "outputs/04_inspection_worldcereal.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

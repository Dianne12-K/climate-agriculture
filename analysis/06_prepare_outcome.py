"""
06 - Build the maize outcome on the 1 km CHELSA template grid (approved plan).

Steps (see outputs/04_inspection_worldcereal.md for why):
  1. Maize in EITHER season: a 10 m pixel is maize if the main OR the second
     season map says maize (the two season windows overlap in time, so adding
     them would double count fields). Cropland = pixel is a crop (0 or 100) in
     either season map; this uses the maize maps' own crop mask so maize is
     always a subset of cropland.
  2. AEZ overlaps (~2.3% of Kenya is covered by two AEZ tiles): OR rule.
     The tiles' 10 m grids are offset by a few metres, so an exact pixel-by-
     pixel OR would first need resampling one tile. Instead each tile's pixels
     are split into "inside the overlap zone" and "outside". Outside counts are
     added up (no double counting possible there); inside the overlap zone the
     cell value is the MAX of the tiles, which is a close lower bound of the
     pixel OR. The upper bound (sum, capped) is saved too, so we can show the
     choice does not matter.
  3. Aggregate 10 m pixels to the ~1 km template grid as COUNTS (land, crop,
     maize, maize main, maize second) -> crop share and maize share of cropland.
     Each 10 m pixel is assigned to the 1 km cell containing its centre.
  4. Observation cells: inside Kenya with crop share >= 5% (sensitivity: 2%, 10%).
  5. Presence = maize share of cropland >= 0.3; the distribution of shares is
     plotted so the threshold can be checked.

Inputs : data/worldcereal/*maize*_classification.tif, WorldCereal_AEZ.geojson,
         CHELSA template grid, GADM counties
Outputs: processed/outcome/maize_counts_1km.tif   (multi-band counts + shares)
         processed/outcome/county_id_1km.tif      (0 = outside Kenya)
         processed/outcome/observations_1km.csv   (one row per Kenya cell with cropland)
         outputs/tables/06_outcome_*.csv, outputs/maps/06_outcome_*.png,
         outputs/06_outcome_summary.md
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import common  # noqa: F401  (sets PROJ/GDAL paths; must be first)
from common import (DATA, MAPS, OUTPUTS, PROCESSED, TABLES, TEMPLATE, KENYA_FILE,
                    load_counties, md_table)

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import rasterio.plot
import shapely
from rasterio.features import rasterize
from rasterio.windows import Window, from_bounds

WC = DATA / "worldcereal"
OUT = PROCESSED / "outcome"
N_WORKERS = max(1, min(8, (os.cpu_count() or 2) - 2))
BANDS = ["n_land", "n_crop", "n_maize", "n_maize_main", "n_maize_second"]
CROP_THRESHOLDS = [0.02, 0.05, 0.10]
MAIN_CROP_THRESHOLD = 0.05
PRESENCE_THRESHOLD = 0.3


# ------------------------------------------------------------------ inputs
def tiles_by_aez():
    out = {}
    for f in sorted(WC.glob("*_maize_*_classification.tif")):
        aez, season = f.stem.split("_")[:2]
        out.setdefault(aez, {})["main" if season == "tc-maize-main" else "second"] = f
    return out


def overlap_zone(aez_ids):
    """Area covered by 2 or more AEZ polygons (EPSG:4326)."""
    aez = gpd.read_file(WC / "WorldCereal_AEZ.geojson")
    g = list(aez[aez.aez_id.astype(str).isin(aez_ids)].geometry.make_valid())
    parts = [g[i].intersection(g[j]) for i in range(len(g)) for j in range(i + 1, len(g))]
    return shapely.union_all([p for p in parts if not p.is_empty])


# ------------------------------------------------------------------ worker
_W = {}


def _init(main_path, second_path, overlap_wkb, grid):
    _W["main"] = rasterio.open(main_path)
    _W["second"] = rasterio.open(second_path)
    _W["overlap"] = shapely.from_wkb(overlap_wkb)
    _W["grid"] = grid  # (x0, y0, res, width, height) of the 1 km template


def _process_row(blocks):
    """Count 10 m pixels per 1 km cell for one row of 1024x1024 blocks.
    Returns a list of (row0, col0, counts[2 zones, 5 bands, nr, nc])."""
    m_ds, s_ds, ov = _W["main"], _W["second"], _W["overlap"]
    gx0, gy0, gres, gw, gh = _W["grid"]
    t = m_ds.transform
    out = []
    for win in blocks:
        main = m_ds.read(1, window=win)
        second = s_ds.read(1, window=win)
        land = (main != 255) | (second != 255)
        if not land.any():
            continue
        crop = (main == 0) | (main == 100) | (second == 0) | (second == 100)
        mz_main, mz_second = main == 100, second == 100
        maize = mz_main | mz_second

        # which 1 km cell each 10 m pixel centre falls in
        cols = win.col_off + np.arange(int(win.width)) + 0.5
        rows = win.row_off + np.arange(int(win.height)) + 0.5
        lon = t.c + cols * t.a
        lat = t.f + rows * t.e
        cc = np.floor((lon - gx0) / gres).astype(np.int64)
        rr = np.floor((gy0 - lat) / gres).astype(np.int64)
        c0, c1, r0, r1 = cc.min(), cc.max(), rr.min(), rr.max()
        nr, nc = r1 - r0 + 1, c1 - c0 + 1
        idx = ((rr - r0)[:, None] * nc + (cc - c0)[None, :])
        inside_grid = ((rr >= 0) & (rr < gh))[:, None] & ((cc >= 0) & (cc < gw))[None, :]

        # overlap-zone mask for this block (usually empty -> fast)
        box = shapely.box(*rasterio.windows.bounds(win, t))
        if ov.is_empty or not ov.intersects(box):
            zone = np.zeros(main.shape, dtype=bool)
        elif ov.contains(box):
            zone = np.ones(main.shape, dtype=bool)
        else:
            zone = rasterize([(ov, 1)], out_shape=main.shape,
                             transform=rasterio.windows.transform(win, t), fill=0, dtype="uint8").astype(bool)

        counts = np.zeros((2, len(BANDS), nr * nc), dtype=np.int64)
        for z, zmask in enumerate((~zone & inside_grid, zone & inside_grid)):
            if not zmask.any():
                continue
            for b, layer in enumerate((land, crop, maize, mz_main, mz_second)):
                sel = idx[layer & zmask]
                if sel.size:
                    counts[z, b] += np.bincount(sel, minlength=nr * nc)
        out.append((int(r0), int(c0), counts.reshape(2, len(BANDS), nr, nc)))
    return out


def count_aez(paths, overlap, grid, kenya_bounds):
    """Counts for one AEZ on the template grid: array [2 zones, 5 bands, H, W]."""
    with rasterio.open(paths["main"]) as m, rasterio.open(paths["second"]) as s:
        assert m.transform == s.transform and m.shape == s.shape, "main/second grids differ"
        bh, bw = m.block_shapes[0]
        full = Window(0, 0, m.width, m.height)
        win = from_bounds(*kenya_bounds, m.transform).intersection(full)
        c0, r0 = int(win.col_off // bw), int(win.row_off // bh)
        c1 = int(np.ceil((win.col_off + win.width) / bw))
        r1 = int(np.ceil((win.row_off + win.height) / bh))
    tasks = [[Window(c * bw, r * bh, bw, bh).intersection(full) for c in range(c0, c1)]
             for r in range(r0, r1)]
    gw, gh = grid[3], grid[4]
    acc = np.zeros((2, len(BANDS), gh + 2, gw + 2), dtype=np.int64)  # +2: pixels just past the edge
    t0 = time.time()
    with ProcessPoolExecutor(N_WORKERS, initializer=_init,
                             initargs=(str(paths["main"]), str(paths["second"]),
                                       shapely.to_wkb(overlap), grid)) as pool:
        for i, res in enumerate(pool.map(_process_row, tasks), 1):
            for r0_, c0_, cnt in res:
                nr, nc = cnt.shape[2:]
                rs, cs = max(r0_, 0), max(c0_, 0)
                re_, ce = min(r0_ + nr, gh), min(c0_ + nc, gw)
                if re_ > rs and ce > cs:
                    acc[:, :, rs:re_, cs:ce] += cnt[:, :, rs - r0_:re_ - r0_, cs - c0_:ce - c0_]
            print(f"\r    block row {i}/{len(tasks)} ({time.time() - t0:.0f} s)", end="", flush=True)
    print()
    return acc[:, :, :gh, :gw]


# ------------------------------------------------------------------ main
def main():
    for d in (OUT, TABLES, MAPS):
        d.mkdir(parents=True, exist_ok=True)
    with rasterio.open(TEMPLATE) as t:
        tt, gw, gh, crs = t.transform, t.width, t.height, t.crs
    grid = (tt.c, tt.f, tt.a, gw, gh)
    pix_per_cell = None

    kenya = gpd.read_file(KENYA_FILE)
    counties = load_counties()
    kenya_bounds = tuple(kenya.total_bounds)
    tiles = tiles_by_aez()
    overlap = overlap_zone(list(tiles))
    print(f"AEZs: {', '.join(tiles)}; overlap zone {overlap.area:.3f} deg2")

    per_aez = {}
    for aez, paths in tiles.items():
        print(f"  AEZ {aez}")
        per_aez[aez] = count_aez(paths, overlap, grid, kenya_bounds)
        with rasterio.open(paths["main"]) as m:
            pix_per_cell = (tt.a / m.res[0]) * (abs(tt.e) / m.res[1])

    stack = np.stack(list(per_aez.values()))            # [aez, zone, band, H, W]
    outside = stack[:, 0].sum(0)                        # outside overlap: add up
    inside_max = stack[:, 1].max(0)                     # overlap: OR ~ max ...
    inside_sum = stack[:, 1].sum(0)                     # ... upper bound = sum
    counts = outside + inside_max                        # [band, H, W]
    counts_upper = outside + inside_sum
    n_land, n_crop, n_maize, n_main, n_second = counts

    # sanity: no cell may contain more 10 m pixels than physically fit in it
    over = (n_land > 1.02 * pix_per_cell).sum()
    print(f"  pixels per 1 km cell ~{pix_per_cell:,.0f}; cells over capacity: {over}")

    with np.errstate(invalid="ignore", divide="ignore"):
        crop_share = np.where(n_land > 0, n_crop / n_land, np.nan).astype("float32")
        maize_share = np.where(n_crop > 0, n_maize / n_crop, np.nan).astype("float32")
        maize_share_upper = np.where(counts_upper[1] > 0,
                                     np.minimum(counts_upper[2] / counts_upper[1], 1), np.nan).astype("float32")

    county_id = rasterize(((g, int(c)) for g, c in zip(counties.geometry, counties.cid)),
                          out_shape=(gh, gw), transform=tt, fill=0, dtype="uint8")
    overlap_cells = (stack[:, 1, 0] > 0).sum(0) >= 2

    # ---- write rasters
    prof = dict(driver="GTiff", width=gw, height=gh, crs=crs, transform=tt,
                compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(OUT / "maize_counts_1km.tif", "w", count=8, dtype="float32",
                       nodata=np.nan, **prof) as dst:
        layers = [*counts.astype("float32"), crop_share, maize_share, overlap_cells.astype("float32")]
        names = BANDS + ["crop_share", "maize_share_of_crop", "aez_overlap_cell"]
        for i, (arr, name) in enumerate(zip(layers, names), 1):
            dst.write(arr, i)
            dst.set_band_description(i, name)
        dst.update_tags(source="ESA WorldCereal 2021 v100 (Zenodo 7875105)",
                        method="10 m pixel counts per 1 km cell; maize = main OR second season; "
                               "AEZ overlap = max (OR approximation)",
                        script="analysis/06_prepare_outcome.py")
    with rasterio.open(OUT / "county_id_1km.tif", "w", count=1, dtype="uint8", nodata=0, **prof) as dst:
        dst.write(county_id, 1)

    # ---- observation table
    rr, cc = np.nonzero((county_id > 0) & (n_crop > 0))
    xs, ys = rasterio.transform.xy(tt, rr, cc)
    obs = pd.DataFrame(dict(row=rr, col=cc, lon=xs, lat=ys,
                            county=counties.county.to_numpy()[county_id[rr, cc] - 1],
                            n_land=n_land[rr, cc], n_crop=n_crop[rr, cc], n_maize=n_maize[rr, cc],
                            n_maize_main=n_main[rr, cc], n_maize_second=n_second[rr, cc],
                            crop_share=crop_share[rr, cc], maize_share=maize_share[rr, cc],
                            maize_share_upper=maize_share_upper[rr, cc],
                            aez_overlap_cell=overlap_cells[rr, cc]))
    for th in CROP_THRESHOLDS:
        obs[f"obs_crop{int(th * 100):02d}"] = obs.crop_share >= th
    obs["presence"] = (obs.maize_share >= PRESENCE_THRESHOLD).astype("int8")
    obs.to_csv(OUT / "observations_1km.csv", index=False)

    # ---- summaries
    kenya_cells = int((county_id > 0).sum())
    summ = []
    for th in CROP_THRESHOLDS:
        o = obs[obs.crop_share >= th]
        summ.append(dict(crop_threshold=th, n_cells=len(o), pct_of_kenya_cells=100 * len(o) / kenya_cells,
                         n_presence=int(o.presence.sum()), prevalence=o.presence.mean(),
                         mean_maize_share=o.maize_share.mean(),
                         n_counties_with_cells=o.county.nunique()))
    summ = pd.DataFrame(summ)
    summ.to_csv(TABLES / "06_outcome_thresholds.csv", index=False)

    # hectares per 10 m pixel (cell area near the equator / pixels per cell; <0.4% error in Kenya)
    ha = (tt.a * 111_320) * (abs(tt.e) * 110_574) / 1e4 / pix_per_cell
    main_obs = obs[obs[f"obs_crop{int(MAIN_CROP_THRESHOLD * 100):02d}"]]
    by_county = (obs.groupby("county")
                 .agg(crop_ha=("n_crop", lambda x: x.sum() * ha), maize_ha=("n_maize", lambda x: x.sum() * ha),
                      maize_main_ha=("n_maize_main", lambda x: x.sum() * ha),
                      maize_second_ha=("n_maize_second", lambda x: x.sum() * ha))
                 .join(main_obs.groupby("county").agg(n_obs_cells=("presence", "size"),
                                                      prevalence=("presence", "mean")))
                 .reset_index().sort_values("maize_ha", ascending=False))
    by_county.to_csv(TABLES / "06_outcome_by_county.csv", index=False)

    ov = obs[obs.aez_overlap_cell & obs.obs_crop05]
    ov_diff = float((ov.maize_share_upper - ov.maize_share).abs().max()) if len(ov) else 0.0
    ov_flip = int(((ov.maize_share_upper >= PRESENCE_THRESHOLD) != (ov.maize_share >= PRESENCE_THRESHOLD)).sum())

    # ---- maps and histogram
    plot_outcome(obs, main_obs, maize_share, crop_share, county_id, tt, kenya, counties)

    lines = ["# 06 - Maize outcome on the 1 km grid", "",
             "Generated by `analysis/06_prepare_outcome.py`.", "",
             "## Method (approved)", "",
             "- Maize = main OR second season (10 m); cropland = crop pixel in either season map.",
             "- AEZ overlap: pixels outside the overlap zone added; inside it, max of tiles (OR approximation).",
             "- 10 m pixels counted into the CHELSA 30'' template grid (~0.93 km).",
             f"- Observation cells: crop share >= {MAIN_CROP_THRESHOLD:.0%} (sensitivity 2%, 10%).",
             f"- Presence: maize share of cropland >= {PRESENCE_THRESHOLD}.", "",
             "## Totals (Kenya)", "",
             f"- Cropland: {n_crop[county_id > 0].sum() * ha:,.0f} ha; maize (either season): "
             f"{n_maize[county_id > 0].sum() * ha:,.0f} ha "
             f"(main {n_main[county_id > 0].sum() * ha:,.0f}, second {n_second[county_id > 0].sum() * ha:,.0f}).",
             f"- 10 m pixels per 1 km cell: ~{pix_per_cell:,.0f}; cells over capacity (double counting check): {over}.",
             f"- AEZ-overlap cells among observations: {len(ov)}; max difference max-vs-sum maize share: "
             f"{ov_diff:.3f}; presence labels that would flip: {ov_flip}.", "",
             "## Observation cells by cropland threshold", "", md_table(summ, ".3f"), "",
             "## Top 15 counties by maize area", "", md_table(by_county.head(15), ",.1f"), "",
             "## Maps", "", "![outcome](maps/06_outcome_maps.png)", "",
             "![histogram](maps/06_maize_share_histogram.png)", ""]
    (OUTPUTS / "06_outcome_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nDone. See outputs/06_outcome_summary.md")


def plot_outcome(obs, main_obs, maize_share, crop_share, county_id, tt, kenya, counties):
    ext = rasterio.plot.plotting_extent(maize_share, tt)
    in_k = county_id > 0
    obs_mask = in_k & (crop_share >= MAIN_CROP_THRESHOLD)
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.5), constrained_layout=True)
    a0 = axes[0].imshow(np.where(in_k, crop_share, np.nan), extent=ext, cmap="YlOrBr", vmin=0, vmax=0.6)
    fig.colorbar(a0, ax=axes[0], shrink=0.7, label="share of land")
    axes[0].set_title("Cropland share (1 km)")
    a1 = axes[1].imshow(np.where(obs_mask, maize_share, np.nan), extent=ext, cmap="YlGn", vmin=0, vmax=1)
    fig.colorbar(a1, ax=axes[1], shrink=0.7, label="share of cropland")
    axes[1].set_title(f"Maize share of cropland\n(cells with >= {MAIN_CROP_THRESHOLD:.0%} cropland)")
    pres = np.where(obs_mask, (maize_share >= PRESENCE_THRESHOLD).astype(float), np.nan)
    axes[2].imshow(pres, extent=ext, cmap=matplotlib.colors.ListedColormap(["#d9b38c", "#1b7837"]),
                   vmin=0, vmax=1, interpolation="nearest")
    axes[2].set_title(f"Presence (share >= {PRESENCE_THRESHOLD}) / absence\n"
                      f"n = {len(main_obs):,} cells, prevalence {main_obs.presence.mean():.2f}")
    for ax in axes:
        counties.boundary.plot(ax=ax, color="grey", linewidth=0.25)
        kenya.boundary.plot(ax=ax, color="black", linewidth=0.7)
        ax.set_xlim(33.8, 42.0)
        ax.set_ylim(-4.8, 5.1)
    fig.savefig(MAPS / "06_outcome_maps.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.hist(main_obs.maize_share, bins=50, color="#4a8c3f")
    ax.axvline(PRESENCE_THRESHOLD, color="black", linestyle="--", label=f"threshold {PRESENCE_THRESHOLD}")
    ax.set_xlabel("Maize share of cropland in 1 km cell")
    ax.set_ylabel("Number of cells")
    ax.set_title(f"Distribution of maize share (cells with >= {MAIN_CROP_THRESHOLD:.0%} cropland)")
    ax.legend()
    fig.savefig(MAPS / "06_maize_share_histogram.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()

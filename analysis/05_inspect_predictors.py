"""
05 - Inspect the predictor datasets (workflow step 3): CHELSA climate, SoilGrids,
MODIS NDVI and Copernicus DEM. Nothing is changed; we only look and report.

For every layer we check, inside Kenya:
  - CRS, resolution, grid (does it match the CHELSA template grid?)
  - data type, declared nodata, scale/offset
  - value ranges in real units and whether they are physically plausible
  - missing values, suspicious codes (0 / 65535 / -32768), constant layers
Dataset-specific checks:
  CHELSA    : consistency of nodata/scale between baseline and future files, and
              whether "nodata = 0" would wrongly delete real zeros (e.g. 0 mm rain);
              Kenya-mean climate change per GCM x SSP as a sanity check.
  SoilGrids : ISRIC unit conversion factors, sand + silt + clay = 100 %.
  MODIS NDVI: composites per tile-year (expect 23), share of cloud-free pixels
              by month (the rainy seasons are the cloudiest), out-of-range NDVI.
  DEM       : which tiles exist, whether they cover all of Kenya, value range.

Outputs: outputs/tables/05_*.csv, outputs/maps/05_*.png,
         outputs/05_inspection_predictors.md
"""
from pathlib import Path

import common  # noqa: F401  (sets PROJ/GDAL paths; must be first)
from common import DATA, MAPS, OUTPUTS, TABLES, TEMPLATE, KENYA_FILE, kenya_mask_on, md_table

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import rasterio.plot
import shapely
from rasterio.warp import Resampling, reproject

ISSUES = []  # (dataset, severity, message) collected for the report


def issue(dataset, severity, msg):
    ISSUES.append(dict(dataset=dataset, severity=severity, issue=msg))
    print(f"  [{severity}] {dataset}: {msg}")


# ====================================================================== CHELSA
def parse_chelsa(path):
    rel = path.relative_to(DATA / "chelsa").parts
    period = rel[0]
    gcm, ssp = (rel[1], rel[2]) if period != "1981-2010" else ("observed", "historical")
    group = rel[-2]
    tokens = path.stem.split("_")
    if group == "bio":
        var = tokens[1]
    else:
        var = f"{group}_{tokens[tokens.index(group) + 1]}"
    return dict(period=period, gcm=gcm, ssp=ssp, group=group, var=var)


# plausible ranges in real units, for Kenya
PLAUSIBLE = {"bio1": (-5, 35), "bio5": (0, 45), "bio6": (-15, 30), "bio12": (0, 4000),
             "pr": (0, 1200), "tasmax": (-5, 45), "tasmin": (-15, 35)}


def inspect_chelsa():
    print("\nCHELSA")
    with rasterio.open(TEMPLATE) as t:
        tmpl_transform, tmpl_shape = t.transform, (t.height, t.width)
    kmask = kenya_mask_on(tmpl_transform, tmpl_shape)
    rows = []
    files = sorted((DATA / "chelsa").rglob("*.tif"))
    for i, f in enumerate(files, 1):
        info = parse_chelsa(f)
        with rasterio.open(f) as s:
            raw = s.read(1)
            same_grid = (s.transform.almost_equals(tmpl_transform) and (s.height, s.width) == tmpl_shape)
            scale, offset, nodata = s.scales[0], s.offsets[0], s.nodata
            m = kmask if same_grid else kenya_mask_on(s.transform, (s.height, s.width))
        k = raw[m]
        fill = k == 65535
        real = k[~fill].astype("float64") * scale + offset
        rows.append(dict(file=str(f.relative_to(DATA)), **info, dtype=str(raw.dtype),
                         nodata=nodata, scale=scale, offset=offset, same_grid_as_template=same_grid,
                         n_kenya=k.size, n_65535=int(fill.sum()), n_raw_zero=int((k == 0).sum()),
                         min=real.min(), mean=real.mean(), max=real.max(), std=real.std()))
        if i % 200 == 0:
            print(f"  {i}/{len(files)} files read", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "05_chelsa_files.csv", index=False)

    # --- grid consistency
    bad = df[~df.same_grid_as_template]
    if len(bad):
        issue("CHELSA", "HIGH", f"{len(bad)} files are not on the template grid")
    else:
        print(f"  all {len(df)} files share the template grid")

    # --- nodata / scale / offset consistency per variable group
    combos = (df.groupby(["group", "period", "nodata", "scale", "offset"], dropna=False)
              .size().reset_index(name="n_files"))
    combos.to_csv(TABLES / "05_chelsa_nodata_scale_combos.csv", index=False)
    # scale/offset legitimately differ between variables (temperature has an offset,
    # rain does not), so compare each variable with itself across periods/GCMs.
    for v, sub in df.groupby("var"):
        if sub[["scale", "offset"]].drop_duplicates().shape[0] > 1:
            issue("CHELSA", "HIGH", f"'{v}': scale/offset differ between baseline and future files")
    for g, sub in combos.groupby("group"):
        nd = sorted(map(str, sub.nodata.unique()))
        if len(nd) > 1:
            issue("CHELSA", "MEDIUM", f"'{g}': declared nodata differs between files ({', '.join(nd)}); "
                  "preprocessing must set nodata explicitly (65535) instead of trusting the file")

    # --- nodata = 0 on variables where 0 is a real value
    zero_nd = df[(df.nodata == 0) & (df.n_raw_zero > 0)]
    if len(zero_nd):
        worst = zero_nd.groupby("var").n_raw_zero.max().sort_values(ascending=False)
        issue("CHELSA", "HIGH",
              f"{len(zero_nd)} files declare nodata=0 but contain real zeros in Kenya "
              f"(worst: {', '.join(f'{v} up to {n:,} cells' for v, n in worst.head(4).items())}); "
              "reading them with nodata=0 would delete valid dry/zero cells")
    if (df.n_65535 > 0).any():
        # 65535 is also the largest number a uint16 can hold, so in a variable with
        # scale 0.1 it can mean "value >= 6553.5 was clipped" rather than missing.
        worst = df[df.n_65535 > 0].groupby("var").n_65535.agg(["size", "max"])
        issue("CHELSA", "MEDIUM", "65535 (fill or uint16 saturation) inside Kenya: " +
              ", ".join(f"{v} in {r['size']} files (max {r['max']} cells)" for v, r in worst.iterrows()))

    # --- constant layers
    const = df[df.period == "1981-2010"].query("std < 1e-9")
    for v in const["var"]:
        issue("CHELSA", "LOW", f"'{v}' is constant across Kenya (no information) -> drop")

    # --- plausibility
    for _, r in df.iterrows():
        key = r["var"] if r["var"] in PLAUSIBLE else r["group"]
        if key in PLAUSIBLE:
            lo, hi = PLAUSIBLE[key]
            if r["min"] < lo or r["max"] > hi:
                issue("CHELSA", "MEDIUM", f"{r['file']}: range {r['min']:.1f}..{r['max']:.1f} outside {lo}..{hi}")

    # --- climate change sanity table (Kenya means)
    base = df[df.period == "1981-2010"].set_index("var")["mean"]
    fut = df[df.period != "1981-2010"]
    ch = []
    for (gcm, ssp), sub in fut.groupby(["gcm", "ssp"]):
        s = sub.set_index("var")["mean"]
        mam = sum(s[f"pr_{m:02d}"] for m in (3, 4, 5)); mam0 = sum(base[f"pr_{m:02d}"] for m in (3, 4, 5))
        ond = sum(s[f"pr_{m:02d}"] for m in (10, 11, 12)); ond0 = sum(base[f"pr_{m:02d}"] for m in (10, 11, 12))
        ch.append(dict(gcm=gcm, ssp=ssp,
                       d_bio1_C=s["bio1"] - base["bio1"],
                       d_bio5_C=s["bio5"] - base["bio5"],
                       d_bio12_pct=100 * (s["bio12"] / base["bio12"] - 1),
                       d_MAM_rain_pct=100 * (mam / mam0 - 1),
                       d_OND_rain_pct=100 * (ond / ond0 - 1)))
    change = pd.DataFrame(ch)
    change.to_csv(TABLES / "05_chelsa_kenya_change.csv", index=False)
    return df, change


# ====================================================================== SoilGrids
# ISRIC conversion factors: real value = raw / factor (https://www.isric.org/explore/soilgrids/faq-soilgrids)
SOIL_UNITS = {"bdod": (100, "kg/dm3"), "cec": (10, "cmol(c)/kg"), "cfvo": (10, "vol %"),
              "clay": (10, "%"), "sand": (10, "%"), "silt": (10, "%"),
              "nitrogen": (100, "g/kg"), "phh2o": (10, "pH"), "soc": (10, "g/kg")}
SOIL_PLAUSIBLE = {"bdod": (0.2, 2.2), "cec": (0, 150), "cfvo": (0, 100), "clay": (0, 100),
                  "sand": (0, 100), "silt": (0, 100), "nitrogen": (0, 50), "phh2o": (3, 11), "soc": (0, 600)}


def inspect_soil():
    print("\nSoilGrids")
    files = sorted((DATA / "soilgrids").glob("*.tif"))
    rows, arrays, ref = [], {}, None
    for f in files:
        var, depth = f.stem.split("_")[:2]
        with rasterio.open(f) as s:
            raw = s.read(1)
            if ref is None:
                ref = (s.transform, raw.shape, s.crs)
                kmask = kenya_mask_on(s.transform, raw.shape, s.crs)
            same = s.transform.almost_equals(ref[0]) and raw.shape == ref[1]
            nd, file_scale = s.nodata, s.scales[0]
        k = raw[kmask]
        miss = (k == nd) if nd is not None else np.zeros(k.shape, bool)
        factor, unit = SOIL_UNITS[var]
        real = k[~miss] / factor
        rows.append(dict(file=f.name, var=var, depth=depth, unit=unit, factor=factor, dtype=str(raw.dtype),
                         nodata=nd, file_scale=file_scale, same_grid=same, res_m=ref[0].a, n_kenya=k.size,
                         pct_missing=100 * miss.mean(), min=real.min(), mean=real.mean(), max=real.max()))
        arrays[(var, depth)] = np.where(raw == nd, np.nan, raw / factor) if nd is not None else raw / factor
        lo, hi = SOIL_PLAUSIBLE[var]
        if real.min() < lo or real.max() > hi:
            issue("SoilGrids", "MEDIUM", f"{f.name}: {real.min():.2f}..{real.max():.2f} {unit} outside {lo}..{hi}")
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "05_soilgrids_files.csv", index=False)
    if not df.same_grid.all():
        issue("SoilGrids", "HIGH", "not all layers share one grid")
    print(f"  CRS {ref[2].to_string()[:45]}..., {ref[0].a:.0f} m, {ref[1][1]}x{ref[1][0]}")
    if df.file_scale.eq(1).all():
        issue("SoilGrids", "INFO", "file metadata says scale=1.0 but values are integer-coded; "
              "ISRIC factors applied (e.g. pH/10, clay g/kg/10 -> %)")
    miss = df.pct_missing.max()
    if miss > 0.5:
        issue("SoilGrids", "MEDIUM", f"up to {miss:.1f}% of Kenya cells missing (water bodies, urban, rock)")

    # texture closure: sand + silt + clay should be ~100 %
    tex = []
    for d in sorted(df.depth.unique()):
        tot = arrays[("sand", d)] + arrays[("silt", d)] + arrays[("clay", d)]
        t = tot[kmask & np.isfinite(tot)]
        tex.append(dict(depth=d, mean_total_pct=t.mean(), pct_cells_off_by_more_than_2=100 * (np.abs(t - 100) > 2).mean()))
    tex = pd.DataFrame(tex)
    tex.to_csv(TABLES / "05_soilgrids_texture_closure.csv", index=False)
    if (tex.pct_cells_off_by_more_than_2 > 1).any():
        issue("SoilGrids", "LOW", "sand+silt+clay deviates from 100% by >2 points in >1% of cells")
    return df, tex, arrays, ref


# ====================================================================== MODIS NDVI
REL_CLASSES = {0: "good", 1: "marginal", 2: "snow_ice", 3: "cloudy", 255: "fill"}


def inspect_ndvi():
    print("\nMODIS NDVI")
    rows = []
    for tile_dir in sorted((DATA / "modis_ndvi").iterdir()):
        tile = tile_dir.name
        rel_files = sorted(tile_dir.glob("*_pixel_reliability.tif"))
        kmask = None
        for i, rf in enumerate(rel_files):
            nf = Path(str(rf).replace("_pixel_reliability", "_NDVI"))
            doy_token = rf.name.split(".")[1]  # A2021017
            year, doy = int(doy_token[1:5]), int(doy_token[5:])
            month = (pd.Timestamp(year, 1, 1) + pd.Timedelta(days=doy - 1 + 8)).month  # mid-composite
            with rasterio.open(rf) as s:
                rel = s.read(1)
                if kmask is None:
                    kmask = kenya_mask_on(s.transform, rel.shape, s.crs)
                    tile_crs, tile_res, tile_shape = s.crs, s.res, rel.shape
            if not kmask.any():
                continue
            with rasterio.open(nf) as s:
                ndvi = s.read(1)
                nd = s.nodata
            r, v = rel[kmask], ndvi[kmask]
            row = dict(tile=tile, year=year, doy=doy, month=month, n_kenya=int(kmask.sum()))
            for code, name in REL_CLASSES.items():
                row[f"pct_{name}"] = 100 * (r == code).mean()
            valid = v != nd
            row["pct_ndvi_nodata"] = 100 * (~valid).mean()
            row["n_ndvi_out_of_range"] = int(((v < -2000) | (v > 10000))[valid].sum())
            rows.append(row)
        print(f"  {tile}: {len(rel_files)} composites, {int(kmask.sum()) if kmask is not None else 0:,} Kenya pixels, "
              f"{tile_res[0]:.0f} m")
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "05_ndvi_composites.csv", index=False)

    per_year = df.groupby(["tile", "year"]).size().unstack()
    if (per_year != 23).any().any():
        issue("MODIS NDVI", "MEDIUM", "some tile-years do not have 23 composites")
    else:
        print("  all tile-years have 23 composites")
    if df.n_ndvi_out_of_range.sum():
        issue("MODIS NDVI", "MEDIUM", f"{df.n_ndvi_out_of_range.sum():,} NDVI values outside -0.2..1.0")

    # area-weighted share of usable (good + marginal) pixels by calendar month
    df["usable"] = df.pct_good + df.pct_marginal
    w = df.assign(wu=df.usable * df.n_kenya)
    by_month = (w.groupby("month").wu.sum() / w.groupby("month").n_kenya.sum()).rename("pct_usable")
    by_month = pd.concat([by_month, (w.assign(wc=df.pct_cloudy * df.n_kenya).groupby("month").wc.sum()
                                     / w.groupby("month").n_kenya.sum()).rename("pct_cloudy")], axis=1).reset_index()
    by_month.to_csv(TABLES / "05_ndvi_quality_by_month.csv", index=False)
    worst = by_month.loc[by_month.pct_usable.idxmin()]
    if worst.pct_usable < 80:
        issue("MODIS NDVI", "MEDIUM", f"only {worst.pct_usable:.0f}% usable pixels in month {int(worst.month)} "
              "(cloud); seasonal NDVI needs cloud masking + multi-year compositing")

    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.bar(by_month.month, by_month.pct_usable, color="#4a8c3f", label="good + marginal")
    ax.bar(by_month.month, by_month.pct_cloudy, bottom=by_month.pct_usable, color="#9aa7b8", label="cloudy")
    for lo, hi, lab in [(2.5, 5.5, "long rains"), (9.5, 12.5, "short rains")]:
        ax.axvspan(lo, hi, color="#3b6ea5", alpha=0.08)
        ax.text((lo + hi) / 2, 102, lab, ha="center", fontsize=8, color="#3b6ea5")
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Month (mid-point of 16-day composite)")
    ax.set_ylabel("% of Kenya pixels, 2012-2021")
    ax.set_ylim(0, 108)
    ax.set_title("MODIS MOD13A1 pixel reliability over Kenya")
    ax.legend(loc="lower left", fontsize=8)
    fig.savefig(MAPS / "05_ndvi_quality_by_month.png", dpi=150)
    plt.close(fig)
    return df, by_month


# ====================================================================== DEM
def inspect_dem():
    print("\nCopernicus DEM")
    files = sorted((DATA / "cop_dem90").glob("*.tif"))
    rows, footprints = [], []
    for f in files:
        with rasterio.open(f) as s:
            a = s.read(1)
            rows.append(dict(file=f.name, width=s.width, height=s.height, res_deg=s.res[0], dtype=s.dtypes[0],
                             nodata=s.nodata, min=float(np.nanmin(a)), max=float(np.nanmax(a)),
                             n_nan=int(np.isnan(a).sum()), n_below_minus50=int((a < -50).sum())))
            footprints.append(shapely.box(*s.bounds))
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "05_dem_tiles.csv", index=False)

    ea = "EPSG:6933"
    kenya = gpd.read_file(KENYA_FILE)
    cover = gpd.GeoSeries([shapely.union_all(footprints)], crs="EPSG:4326").to_crs(ea).iloc[0]
    k_ea = kenya.to_crs(ea).geometry.union_all()
    gap_km2 = k_ea.difference(cover).area / 1e6
    print(f"  {len(files)} tiles, Kenya area not covered by any tile: {gap_km2:.2f} km2")
    if gap_km2 > 1:
        issue("DEM", "HIGH", f"{gap_km2:.0f} km2 of Kenya has no DEM tile")
    if df.n_nan.sum() or df.n_below_minus50.sum():
        issue("DEM", "MEDIUM", f"{df.n_nan.sum():,} NaN and {df.n_below_minus50.sum():,} cells < -50 m")
    if df.nodata.isna().all():
        issue("DEM", "INFO", "no nodata declared; ocean is represented by missing tiles, so none needed")
    issue("DEM", "INFO", "Copernicus DEM is a surface model (includes tree canopy/buildings), "
          f"heights above EGM2008 geoid; Kenya range {df['min'].min():.0f}..{df['max'].max():.0f} m")
    return df, gap_km2, files


# ====================================================================== quick look
def quicklook(soil_arrays, soil_ref, dem_files):
    from rasterio.merge import merge
    with rasterio.open(TEMPLATE) as t:
        tt, shp = t.transform, (t.height, t.width)
    kmask = kenya_mask_on(tt, shp)

    def chelsa(name):
        with rasterio.open(DATA / f"chelsa/1981-2010/bio/CHELSA_{name}_1981-2010_V.2.1.tif") as s:
            return s.read(1) * s.scales[0] + s.offsets[0]

    def soil_on_template(var, depth):
        out = np.full(shp, np.nan, dtype="float32")
        reproject(soil_arrays[(var, depth)].astype("float32"), out, src_transform=soil_ref[0],
                  src_crs=soil_ref[2], dst_transform=tt, dst_crs="EPSG:4326",
                  resampling=Resampling.average, src_nodata=np.nan, dst_nodata=np.nan)
        return out

    dem, dem_t = merge([str(f) for f in dem_files], res=(tt.a, -tt.e), bounds=rasterio.transform.array_bounds(*shp, tt),
                       resampling=Resampling.average)
    panels = [(chelsa("bio1"), "Mean annual temperature (C)\nCHELSA bio1 1981-2010", "RdYlBu_r"),
              (chelsa("bio12"), "Annual precipitation (mm)\nCHELSA bio12 1981-2010", "YlGnBu"),
              (chelsa("gdd10"), "Growing degree days >10C\nCHELSA gdd10", "magma"),
              (soil_on_template("phh2o", "0-5cm"), "Soil pH (H2O), 0-5 cm\nSoilGrids", "RdYlGn"),
              (soil_on_template("clay", "0-5cm"), "Clay (%), 0-5 cm\nSoilGrids", "copper_r"),
              (dem[0], "Elevation (m)\nCopernicus DEM GLO-90", "terrain")]
    ext = rasterio.plot.plotting_extent(np.empty(shp), tt)
    kenya = gpd.read_file(KENYA_FILE)
    fig, axes = plt.subplots(2, 3, figsize=(15, 11), constrained_layout=True)
    for ax, (arr, title, cmap) in zip(axes.flat, panels):
        a = np.where(kmask[: arr.shape[0], : arr.shape[1]], arr, np.nan) if arr.shape == shp else arr
        im = ax.imshow(a, extent=ext, cmap=cmap, interpolation="nearest")
        kenya.boundary.plot(ax=ax, color="black", linewidth=0.6)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(33.8, 42.0)
        ax.set_ylim(-4.8, 5.1)
        fig.colorbar(im, ax=ax, shrink=0.7)
    fig.suptitle("Predictor quick look on the 1 km template grid (inspection only)")
    fig.savefig(MAPS / "05_predictors_quicklook.png", dpi=120)
    plt.close(fig)


# ====================================================================== report
def report(chelsa_df, change, soil_df, tex, ndvi_df, ndvi_month, dem_df, dem_gap):
    sev_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "INFO": 3}
    iss = pd.DataFrame(ISSUES)
    iss = iss.sort_values("severity", key=lambda s: s.map(sev_order)).drop_duplicates()
    iss.to_csv(TABLES / "05_issues.csv", index=False)
    # collapse the per-file plausibility warnings into one line per variable for the report
    iss_short = iss.copy()
    iss_short["issue"] = iss_short.issue.str.replace(r"^chelsa\\[^:]+:", "file:", regex=True)

    chelsa_summary = (chelsa_df.assign(kind=np.where(chelsa_df.period == "1981-2010", "baseline", "future"))
                      .groupby(["kind", "group"])
                      .agg(n_files=("file", "size"), nodata=("nodata", lambda x: ", ".join(sorted(map(str, x.unique())))),
                           scale=("scale", "first"), offset=("offset", "first"),
                           files_with_zero_cells=("n_raw_zero", lambda x: int((x > 0).sum())))
                      .reset_index())
    base = chelsa_df[chelsa_df.period == "1981-2010"][["var", "min", "mean", "max", "std", "n_raw_zero"]]

    lines = ["# 05 - Predictor inspection (Kenya)", "",
             "Generated by `analysis/05_inspect_predictors.py`. Nothing was modified.", "",
             "## Issues found", "", md_table(iss_short[["severity", "dataset", "issue"]]), "",
             "## CHELSA v2.1 climate", "",
             f"{len(chelsa_df)} layers, all EPSG:4326 at 30 arc-seconds; "
             f"{int(chelsa_df.same_grid_as_template.sum())} on the template grid.", "",
             md_table(chelsa_summary), "",
             "### Baseline 1981-2010, Kenya, real units", "", md_table(base, ".1f"), "",
             "### Kenya-mean change 2041-2070 vs 1981-2010", "", md_table(change, ".2f"), "",
             "## SoilGrids 2.0", "", md_table(soil_df.drop(columns=["file"]), ".2f"), "",
             "Texture closure (sand + silt + clay):", "", md_table(tex, ".2f"), "",
             "## MODIS NDVI (MOD13A1, 2012-2021)", "",
             f"{ndvi_df.groupby('tile').size().to_dict()} composites per tile.", "",
             md_table(ndvi_month, ".1f"), "", "![ndvi quality](maps/05_ndvi_quality_by_month.png)", "",
             "## Copernicus DEM GLO-90", "",
             f"{len(dem_df)} tiles; Kenya area without a tile: {dem_gap:.2f} km2; "
             f"range {dem_df['min'].min():.0f} to {dem_df['max'].max():.0f} m; "
             f"NaN cells: {dem_df.n_nan.sum()}.", "",
             "## Quick look", "", "![predictors](maps/05_predictors_quicklook.png)", ""]
    (OUTPUTS / "05_inspection_predictors.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    for d in (TABLES, MAPS):
        d.mkdir(parents=True, exist_ok=True)
    chelsa_df, change = inspect_chelsa()
    soil_df, tex, soil_arrays, soil_ref = inspect_soil()
    ndvi_df, ndvi_month = inspect_ndvi()
    dem_df, dem_gap, dem_files = inspect_dem()
    quicklook(soil_arrays, soil_ref, dem_files)
    report(chelsa_df, change, soil_df, tex, ndvi_df, ndvi_month, dem_df, dem_gap)
    print("\nDone. See outputs/05_inspection_predictors.md")


if __name__ == "__main__":
    main()

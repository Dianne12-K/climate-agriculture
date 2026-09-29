"""
07 - Put every predictor on the 1 km CHELSA template grid (approved plan).

  A. CHELSA climate (baseline 1981-2010 + 5 GCMs x 3 SSPs, 2041-2070)
     - convert to real units with each file's scale/offset
     - ignore the declared nodata (it is 0 in some future files, which would
       delete real zeros); treat 65535 as the only special code
     - 65535 is also the uint16 maximum: if the neighbouring cells are close to
       that maximum the value was clipped ("censored"), so it is set to the cap;
       otherwise it is genuinely missing (NaN)
     - drop fcf (frost change frequency) and scd (snow cover days): ~0 in Kenya
     - derive: long-rains (MAM) and short-rains (OND) rainfall, mean Tmax in
       MAM and OND, number of months with mean Tmax > 30 C (heat stress)
  B. SoilGrids 250 m
     - ISRIC factors to real units; thickness-weighted 0-30 cm mean (5/10/15 cm)
     - available water capacity (AWC) with Saxton & Rawls (2006) pedotransfer
       functions, reduced by the coarse-fragment volume, in mm for 0-30 cm
     - average onto the 1 km grid (Homolosine -> EPSG:4326)
  C. MODIS NDVI 2012-2021
     - keep pixels with reliability 0 (good) or 1 (marginal); scale 1/10000
     - calendar-month medians over all composites of the 10 years
     - derived: MAM, OND, Jan-Feb (dry season) means, annual mean, amplitude
  D. Copernicus DEM 90 m
     - slope computed at 90 m (degrees, latitude-corrected pixel size)
     - elevation mean, slope mean and elevation SD (ruggedness) per 1 km cell

Tiles (MODIS, DEM) are mosaicked with a pixel-count-weighted average, so a 1 km
cell straddling two tiles averages all source pixels inside it.

Outputs: processed/predictors/climate_<scenario>.tif (one per scenario, same bands)
         processed/predictors/soil.tif, ndvi_2012_2021.tif, terrain.tif
         outputs/tables/07_predictor_variables.csv, 07_predictor_checks.csv
         outputs/maps/07_predictors.png, outputs/07_predictors_summary.md
"""
import time
import warnings
from pathlib import Path

import common  # noqa: F401  (sets PROJ/GDAL paths; must be first)
from common import DATA, MAPS, OUTPUTS, PROCESSED, TABLES, TEMPLATE, KENYA_FILE, kenya_mask_on, md_table

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import rasterio.plot
from rasterio.warp import Resampling, reproject

OUT = PROCESSED / "predictors"
GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]
SSPS = ["ssp126", "ssp370", "ssp585"]
DROP = {"fcf", "scd"}
BIO_ORDER = [f"bio{i}" for i in range(1, 20)] + ["gdd10", "gsl", "gsp", "gst", "ngd10"]
DERIVED = ["pr_mam", "pr_ond", "tmax_mam", "tmax_ond", "hot_months_tmax30"]
CHECKS = []  # per output band: Kenya stats
ELEV_SHIFT = 1500.0  # m; subtracted before squaring (see prepare_terrain)


def template():
    with rasterio.open(TEMPLATE) as t:
        return t.transform, (t.height, t.width), t.crs


def write_stack(path, layers, names, tt, crs, tags=None):
    h, w = layers[0].shape
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=len(layers),
                       dtype="float32", crs=crs, transform=tt, nodata=np.nan,
                       compress="deflate", predictor=3, tiled=True, blockxsize=256, blockysize=256) as dst:
        for i, (a, n) in enumerate(zip(layers, names), 1):
            dst.write(a.astype("float32"), i)
            dst.set_band_description(i, n)
        dst.update_tags(script="analysis/07_prepare_predictors.py", **(tags or {}))


def record_checks(dataset, names, layers, kmask):
    for n, a in zip(names, layers):
        k = a[kmask]
        CHECKS.append(dict(dataset=dataset, band=n, pct_nan_in_kenya=100 * np.isnan(k).mean(),
                           min=np.nanmin(k), mean=np.nanmean(k), max=np.nanmax(k)))


# ====================================================================== A. climate
def neighbour_max(a):
    """Max of the 8 neighbours (NaN-aware), used to decide if 65535 = clipped high value."""
    p = np.pad(a, 1, constant_values=np.nan)
    out = np.full(a.shape, np.nan, dtype=a.dtype)
    h, w = a.shape
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                out = np.fmax(out, p[1 + dr:1 + dr + h, 1 + dc:1 + dc + w])
    return out


def read_chelsa(path, log):
    """Read one CHELSA layer in real units. The fill code is the largest value the
    file's data type can hold (65535 for uint16, 2147483647 for int32/uint32,
    3.4e38 for float32); the declared nodata is not trusted (it is 0 in some files)."""
    with rasterio.open(path) as s:
        raw = s.read(1)
        scale, offset = s.scales[0], s.offsets[0]
    dmax = np.iinfo(raw.dtype).max if raw.dtype.kind in "iu" else np.finfo(raw.dtype).max
    if raw.dtype.kind in "iu" and np.iinfo(raw.dtype).bits > 16:
        dmax = min(dmax, 2147483647)  # CHELSA uses the int32 maximum also in uint32 files
    fill = raw >= dmax
    val = raw.astype("float32") * scale + offset
    val[fill] = np.nan
    if fill.any():
        censored = np.zeros(raw.shape, dtype=bool)
        cap = np.nan
        if raw.dtype == np.uint16:
            # only 16-bit files can realistically saturate: 65535 next to near-maximum
            # neighbours = value clipped at 6553.5 (e.g. UKESM rainfall on Mt Elgon)
            cap = 65535 * scale + offset
            censored = fill & (neighbour_max(val) >= offset + 0.9 * 65535 * scale)
            val[censored] = cap
        log.append(dict(file=path.name, dtype=str(raw.dtype), n_fill=int(fill.sum()),
                        n_censored_to_cap=int(censored.sum()), n_set_missing=int((fill & ~censored).sum()), cap=cap))
    return val


def chelsa_files(scenario):
    """Return {variable: path} for one scenario ('baseline' or 'GCM_ssp')."""
    if scenario == "baseline":
        root = DATA / "chelsa/1981-2010"
    else:
        gcm, ssp = scenario.rsplit("_", 1)
        root = DATA / f"chelsa/2041-2070/{gcm}/{ssp}"
    files = {}
    for f in (root / "bio").glob("*.tif"):
        files[f.name.split("_")[1]] = f
    for group in ("pr", "tasmax", "tasmin"):
        for f in (root / group).glob("*.tif"):
            tok = f.stem.split("_")
            files[f"{group}_{tok[tok.index(group) + 1]}"] = f
    return files


def prepare_climate(tt, crs, kmask):
    print("\nA. Climate")
    scenarios = ["baseline"] + [f"{g}_{s}" for g in GCMS for s in SSPS]
    log = []
    for sc in scenarios:
        files = chelsa_files(sc)
        get = lambda v: read_chelsa(files[v], log)  # noqa: E731
        layers = [get(v) for v in BIO_ORDER]
        # gdd10 is filled where there are no days above 10 C (alpine cells, ngd10 = 0):
        # the growing degree sum there is 0, not missing
        gdd, ngd = layers[BIO_ORDER.index("gdd10")], layers[BIO_ORDER.index("ngd10")]
        gdd[np.isnan(gdd) & (ngd == 0)] = 0.0
        pr ={m: get(f"pr_{m:02d}") for m in range(1, 13)}
        tx = {m: get(f"tasmax_{m:02d}") for m in range(1, 13)}
        layers += [pr[3] + pr[4] + pr[5], pr[10] + pr[11] + pr[12],
                   (tx[3] + tx[4] + tx[5]) / 3, (tx[10] + tx[11] + tx[12]) / 3,
                   sum((tx[m] > 30).astype("float32") for m in range(1, 13))]
        names = BIO_ORDER + DERIVED
        write_stack(OUT / f"climate_{sc}.tif", layers, names, tt, crs,
                    tags=dict(scenario=sc, source="CHELSA v2.1", period="1981-2010" if sc == "baseline" else "2041-2070"))
        record_checks(f"climate_{sc}", names, layers, kmask)
        print(f"  {sc}: {len(names)} bands", flush=True)
    log = pd.DataFrame(log)
    log.to_csv(TABLES / "07_chelsa_fill_handling.csv", index=False)
    return log


# ====================================================================== B. soil
SOIL_FACTORS = {"bdod": 100, "cec": 10, "cfvo": 10, "clay": 10, "sand": 10, "silt": 10,
                "nitrogen": 100, "phh2o": 10, "soc": 10}
DEPTHS = {"0-5cm": 5, "5-15cm": 10, "15-30cm": 15}


def saxton_rawls_awc(sand_pct, clay_pct, soc_gkg):
    """Available water capacity (m3/m3) = field capacity (33 kPa) - wilting point (1500 kPa).
    Saxton & Rawls (2006) Soil Sci. Soc. Am. J. 70:1569-1578, eqs. 1-2.
    S, C as fractions; OM (%) = SOC * 1.724 / 10, capped at 8% (range of the equations)."""
    S, C = sand_pct / 100, clay_pct / 100
    OM = np.minimum(soc_gkg * 1.724 / 10, 8.0)
    t1500 = -0.024 * S + 0.487 * C + 0.006 * OM + 0.005 * S * OM - 0.013 * C * OM + 0.068 * S * C + 0.031
    w1500 = t1500 + (0.14 * t1500 - 0.02)
    t33 = -0.251 * S + 0.195 * C + 0.011 * OM + 0.006 * S * OM - 0.027 * C * OM + 0.452 * S * C + 0.299
    w33 = t33 + (1.283 * t33 ** 2 - 0.374 * t33 - 0.015)
    return np.clip(w33 - w1500, 0, None)


def prepare_soil(tt, shape, crs, kmask):
    print("\nB. Soil")
    src_t = src_crs = None
    top = {}
    for var, factor in SOIL_FACTORS.items():
        acc = None
        for depth, thick in DEPTHS.items():
            with rasterio.open(DATA / f"soilgrids/{var}_{depth}_mean.tif") as s:
                raw = s.read(1).astype("float32")
                nd = s.nodata
                src_t, src_crs = s.transform, s.crs
            v = np.where(raw == nd, np.nan, raw / factor)
            acc = v * thick if acc is None else acc + v * thick   # NaN if any depth missing
        top[var] = acc / sum(DEPTHS.values())
    awc = saxton_rawls_awc(top["sand"], top["clay"], top["soc"]) * (1 - top["cfvo"] / 100)
    top["awc_mm"] = awc * 300.0  # m3/m3 x 300 mm soil depth

    names, layers = [], []
    for var, a in top.items():
        dst = np.full(shape, np.nan, dtype="float32")
        reproject(a.astype("float32"), dst, src_transform=src_t, src_crs=src_crs, src_nodata=np.nan,
                  dst_transform=tt, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.average)
        names.append(var if var == "awc_mm" else f"{var}_0_30")
        layers.append(dst)
    write_stack(OUT / "soil.tif", layers, names, tt, crs, tags=dict(source="SoilGrids 2.0, 0-30 cm weighted"))
    record_checks("soil", names, layers, kmask)
    print(f"  {len(names)} bands: {', '.join(names)}")


# ====================================================================== weighted mosaic
def add_weighted(arr, src_t, src_crs, tt, shape, crs, acc_sum, acc_cnt):
    """Average `arr` onto the template and accumulate value x (number of source pixels)."""
    val = np.full(shape, np.nan, dtype="float32")
    cnt = np.full(shape, np.nan, dtype="float32")
    reproject(arr.astype("float32"), val, src_transform=src_t, src_crs=src_crs, src_nodata=np.nan,
              dst_transform=tt, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.average)
    ones = np.where(np.isfinite(arr), 1.0, np.nan).astype("float32")
    reproject(ones, cnt, src_transform=src_t, src_crs=src_crs, src_nodata=np.nan,
              dst_transform=tt, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.sum)
    ok = np.isfinite(val) & np.isfinite(cnt) & (cnt > 0)
    acc_sum[ok] += val[ok] * cnt[ok]
    acc_cnt[ok] += cnt[ok]


# ====================================================================== C. NDVI
def prepare_ndvi(tt, shape, crs, kmask):
    print("\nC. NDVI")
    months = range(1, 13)
    sums = {m: np.zeros(shape, "float64") for m in months}
    cnts = {m: np.zeros(shape, "float64") for m in months}
    nobs_sum = {m: np.zeros(shape, "float64") for m in months}
    nobs_cnt = {m: np.zeros(shape, "float64") for m in months}
    for tile_dir in sorted((DATA / "modis_ndvi").iterdir()):
        by_month = {m: [] for m in months}
        for nf in sorted(tile_dir.glob("*_NDVI.tif")):
            rf = Path(str(nf).replace("_NDVI", "_pixel_reliability"))
            tok = nf.name.split(".")[1]
            year, doy = int(tok[1:5]), int(tok[5:])
            month = (pd.Timestamp(year, 1, 1) + pd.Timedelta(days=doy - 1 + 8)).month
            with rasterio.open(nf) as s:
                ndvi = s.read(1).astype("float32")
                nd, src_t, src_crs = s.nodata, s.transform, s.crs
            with rasterio.open(rf) as s:
                rel = s.read(1)
            good = ((rel == 0) | (rel == 1)) & (ndvi != nd)
            by_month[month].append(np.where(good, ndvi / 10000.0, np.nan))
        for m in months:
            stack = np.stack(by_month[m])          # ~20 composites (2 per month x 10 years)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-cloudy pixels -> NaN
                med = np.nanmedian(stack, axis=0)
            nobs = np.isfinite(stack).sum(0).astype("float32")
            add_weighted(med, src_t, src_crs, tt, shape, crs, sums[m], cnts[m])
            add_weighted(nobs, src_t, src_crs, tt, shape, crs, nobs_sum[m], nobs_cnt[m])
        print(f"  {tile_dir.name} done", flush=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        monthly = {m: np.where(cnts[m] > 0, sums[m] / cnts[m], np.nan).astype("float32") for m in months}
    mstack = np.stack([monthly[m] for m in months])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        derived = [np.nanmean(mstack[[2, 3, 4]], 0), np.nanmean(mstack[[9, 10, 11]], 0),
                   np.nanmean(mstack[[0, 1]], 0), np.nanmean(mstack, 0),
                   np.nanmax(mstack, 0) - np.nanmin(mstack, 0)]
    names = ["ndvi_mam", "ndvi_ond", "ndvi_jf", "ndvi_mean", "ndvi_amplitude"] + [f"ndvi_m{m:02d}" for m in months]
    layers = derived + [monthly[m] for m in months]
    write_stack(OUT / "ndvi_2012_2021.tif", layers, names, tt, crs,
                tags=dict(source="MODIS MOD13A1 v6.1, reliability 0/1, monthly medians 2012-2021"))
    record_checks("ndvi", names, layers, kmask)
    # how many cloud-free observations stood behind each monthly median (MAM)?
    mam_nobs = sum(np.where(nobs_cnt[m] > 0, nobs_sum[m] / np.maximum(nobs_cnt[m], 1), 0) for m in (3, 4, 5))
    low = float((mam_nobs[kmask] < 10).mean() * 100)
    print(f"  {len(names)} bands; Kenya cells with <10 cloud-free MAM observations (of ~60): {low:.1f}%")
    return low


# ====================================================================== D. terrain
def prepare_terrain(tt, shape, crs, kmask):
    print("\nD. Terrain")
    acc = {k: (np.zeros(shape, "float64"), np.zeros(shape, "float64")) for k in ("elev", "elev2", "slope")}
    files = sorted((DATA / "cop_dem90").glob("*.tif"))
    for i, f in enumerate(files, 1):
        with rasterio.open(f) as s:
            z = s.read(1).astype("float32")
            t, c = s.transform, s.crs
        rows = np.arange(z.shape[0])
        lat = t.f + (rows + 0.5) * t.e
        dy = abs(t.e) * 110_574.0
        dx = (t.a * 111_320.0 * np.cos(np.radians(lat)))[:, None]
        gy, gx = np.gradient(z)
        slope = np.degrees(np.arctan(np.hypot(gx / dx, gy / dy)))
        # SD via E[(z-c)^2] - (E[z]-c)^2; shifting by c keeps float32 averaging precise
        zc = z - ELEV_SHIFT
        for k, arr in (("elev", zc), ("elev2", zc.astype("float64") ** 2), ("slope", slope)):
            add_weighted(arr, t, c, tt, shape, crs, *acc[k])
        if i % 20 == 0:
            print(f"  {i}/{len(files)} tiles", flush=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = {k: np.where(n > 0, s_ / n, np.nan) for k, (s_, n) in acc.items()}
    elev_sd = np.sqrt(np.clip(mean["elev2"] - mean["elev"] ** 2, 0, None))
    names = ["elevation", "slope_deg", "elevation_sd"]
    layers = [(mean["elev"] + ELEV_SHIFT).astype("float32"), mean["slope"].astype("float32"), elev_sd.astype("float32")]
    write_stack(OUT / "terrain.tif", layers, names, tt, crs,
                tags=dict(source="Copernicus DEM GLO-90; slope at 90 m, averaged to 1 km"))
    record_checks("terrain", names, layers, kmask)
    print(f"  {', '.join(names)}")


# ====================================================================== variables table + maps
VARIABLES = [
    ("bio1", "climate", "C", "Annual mean temperature"), ("bio2", "climate", "C", "Mean diurnal range"),
    ("bio3", "climate", "%", "Isothermality"), ("bio4", "climate", "C x100", "Temperature seasonality (SD x100)"),
    ("bio5", "climate", "C", "Max temperature of warmest month"), ("bio6", "climate", "C", "Min temperature of coldest month"),
    ("bio7", "climate", "C", "Temperature annual range"), ("bio8", "climate", "C", "Mean temperature of wettest quarter"),
    ("bio9", "climate", "C", "Mean temperature of driest quarter"), ("bio10", "climate", "C", "Mean temperature of warmest quarter"),
    ("bio11", "climate", "C", "Mean temperature of coldest quarter"), ("bio12", "climate", "mm", "Annual precipitation"),
    ("bio13", "climate", "mm", "Precipitation of wettest month"), ("bio14", "climate", "mm", "Precipitation of driest month"),
    ("bio15", "climate", "%", "Precipitation seasonality (CV)"), ("bio16", "climate", "mm", "Precipitation of wettest quarter"),
    ("bio17", "climate", "mm", "Precipitation of driest quarter"), ("bio18", "climate", "mm", "Precipitation of warmest quarter"),
    ("bio19", "climate", "mm", "Precipitation of coldest quarter"), ("gdd10", "climate", "C day", "Growing degree days > 10 C"),
    ("gsl", "climate", "days", "Growing season length"), ("gsp", "climate", "mm", "Growing season precipitation"),
    ("gst", "climate", "C", "Growing season mean temperature"), ("ngd10", "climate", "days", "Number of growing degree days > 10 C"),
    ("pr_mam", "climate", "mm", "Long-rains rainfall (Mar-May)"), ("pr_ond", "climate", "mm", "Short-rains rainfall (Oct-Dec)"),
    ("tmax_mam", "climate", "C", "Mean daily max temperature, Mar-May"), ("tmax_ond", "climate", "C", "Mean daily max temperature, Oct-Dec"),
    ("hot_months_tmax30", "climate", "months", "Months with mean Tmax > 30 C"),
    ("bdod_0_30", "soil", "kg/dm3", "Bulk density"), ("cec_0_30", "soil", "cmol(c)/kg", "Cation exchange capacity"),
    ("cfvo_0_30", "soil", "vol %", "Coarse fragments"), ("clay_0_30", "soil", "%", "Clay"), ("sand_0_30", "soil", "%", "Sand"),
    ("silt_0_30", "soil", "%", "Silt"), ("nitrogen_0_30", "soil", "g/kg", "Total nitrogen"), ("phh2o_0_30", "soil", "pH", "pH in water"),
    ("soc_0_30", "soil", "g/kg", "Soil organic carbon"), ("awc_mm", "soil", "mm", "Available water capacity 0-30 cm (Saxton-Rawls)"),
    ("ndvi_mam", "ndvi", "-", "NDVI long rains"), ("ndvi_ond", "ndvi", "-", "NDVI short rains"),
    ("ndvi_jf", "ndvi", "-", "NDVI dry season (Jan-Feb)"), ("ndvi_mean", "ndvi", "-", "NDVI annual mean"),
    ("ndvi_amplitude", "ndvi", "-", "NDVI seasonal amplitude"),
    ("elevation", "terrain", "m", "Mean elevation"), ("slope_deg", "terrain", "deg", "Mean slope (90 m)"),
    ("elevation_sd", "terrain", "m", "Elevation SD within cell (ruggedness)"),
]


def maps(kmask, tt, shape):
    def band(file, name):
        with rasterio.open(OUT / file) as s:
            return s.read(list(s.descriptions).index(name) + 1)
    panels = [("climate_baseline.tif", "pr_mam", "Long-rains rainfall (mm)", "YlGnBu"),
              ("climate_baseline.tif", "pr_ond", "Short-rains rainfall (mm)", "YlGnBu"),
              ("climate_baseline.tif", "hot_months_tmax30", "Months with Tmax > 30 C", "OrRd"),
              ("soil.tif", "awc_mm", "Available water 0-30 cm (mm)", "BuGn"),
              ("soil.tif", "phh2o_0_30", "Soil pH 0-30 cm", "RdYlGn"),
              ("soil.tif", "soc_0_30", "Soil organic carbon (g/kg)", "copper_r"),
              ("ndvi_2012_2021.tif", "ndvi_jf", "NDVI dry season (Jan-Feb)", "Greens"),
              ("ndvi_2012_2021.tif", "ndvi_amplitude", "NDVI seasonal amplitude", "PuBuGn"),
              ("terrain.tif", "slope_deg", "Slope (degrees)", "cividis")]
    ext = rasterio.plot.plotting_extent(np.empty(shape), tt)
    kenya = gpd.read_file(KENYA_FILE)
    fig, axes = plt.subplots(3, 3, figsize=(14, 15), constrained_layout=True)
    for ax, (f, n, title, cmap) in zip(axes.flat, panels):
        a = np.where(kmask, band(f, n), np.nan)
        lo, hi = np.nanpercentile(a, [2, 98])
        im = ax.imshow(a, extent=ext, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        kenya.boundary.plot(ax=ax, color="black", linewidth=0.5)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(33.8, 42.0)
        ax.set_ylim(-4.8, 5.1)
        fig.colorbar(im, ax=ax, shrink=0.7)
    fig.suptitle("Selected predictors on the 1 km grid (baseline)")
    fig.savefig(MAPS / "07_predictors.png", dpi=110)
    plt.close(fig)


def checks_from_file(dataset, path, kmask):
    """Re-read an existing output so the summary covers parts that were not re-run."""
    with rasterio.open(path) as s:
        record_checks(dataset, list(s.descriptions), list(s.read()), kmask)


def main(parts):
    """parts: subset of {'climate', 'soil', 'ndvi', 'terrain'}; others are re-read from disk.
    Example: python analysis/07_prepare_predictors.py climate"""
    t0 = time.time()
    for d in (OUT, TABLES, MAPS):
        d.mkdir(parents=True, exist_ok=True)
    tt, shape, crs = template()
    kmask = kenya_mask_on(tt, shape)
    print("Running:", ", ".join(sorted(parts)))

    if "climate" in parts:
        censor_log = prepare_climate(tt, crs, kmask)
    else:
        censor_log = pd.read_csv(TABLES / "07_chelsa_fill_handling.csv")
        for f in sorted(OUT.glob("climate_*.tif")):
            checks_from_file(f.stem, f, kmask)
    if "soil" in parts:
        prepare_soil(tt, shape, crs, kmask)
    else:
        checks_from_file("soil", OUT / "soil.tif", kmask)
    if "ndvi" in parts:
        low_mam = prepare_ndvi(tt, shape, crs, kmask)
        (OUT / "ndvi_low_mam_pct.txt").write_text(f"{low_mam}")
    else:
        low_mam = float((OUT / "ndvi_low_mam_pct.txt").read_text()) if (OUT / "ndvi_low_mam_pct.txt").exists() else np.nan
        checks_from_file("ndvi", OUT / "ndvi_2012_2021.tif", kmask)
    if "terrain" in parts:
        prepare_terrain(tt, shape, crs, kmask)
    else:
        checks_from_file("terrain", OUT / "terrain.tif", kmask)

    pd.DataFrame(VARIABLES, columns=["name", "group", "units", "description"]).assign(
        scenario_dependent=lambda d: d.group.eq("climate")).to_csv(TABLES / "07_predictor_variables.csv", index=False)
    checks = pd.DataFrame(CHECKS)
    checks.to_csv(TABLES / "07_predictor_checks.csv", index=False)
    maps(kmask, tt, shape)

    base = checks[checks.dataset.isin(["climate_baseline", "soil", "ndvi", "terrain"])]
    base = base[~base.band.str.match(r"ndvi_m\d\d")]
    worst_nan = checks.groupby("dataset").pct_nan_in_kenya.max().reset_index()
    cs = (censor_log.assign(variable=censor_log.file.str.extract(r"CHELSA_(bio\d+|gdd10|ngd10|gsl|gsp|gst)_",
                                                                  expand=False).fillna("monthly"))
          .groupby(["variable", "dtype"])[["n_fill", "n_censored_to_cap", "n_set_missing"]].sum().reset_index()
          if len(censor_log) else pd.DataFrame())
    lines = ["# 07 - Predictors on the 1 km grid", "",
             "Generated by `analysis/07_prepare_predictors.py`. Files in `processed/predictors/`.", "",
             "## CHELSA fill values (whole clipped grid, all 16 scenarios)", "",
             "Fill = largest value of the file's data type. Censored = 16-bit value clipped at the maximum "
             "(set to the cap); otherwise set missing. gdd10 fill with ngd10 = 0 was set to 0 afterwards.", "",
             md_table(cs) if len(cs) else "No fill values.", "",
             f"## NDVI: Kenya cells with <10 cloud-free long-rains observations: {low_mam:.1f}%", "",
             "## Missing values inside Kenya (max % over bands, per file)", "", md_table(worst_nan, ".2f"), "",
             "## Baseline predictor ranges inside Kenya", "", md_table(base, ".2f"), "",
             "![predictors](maps/07_predictors.png)", "",
             f"Runtime of this run: {(time.time() - t0) / 60:.1f} min."]
    (OUTPUTS / "07_predictors_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. See outputs/07_predictors_summary.md")


if __name__ == "__main__":
    import sys
    ALL = {"climate", "soil", "ndvi", "terrain"}
    requested = set(sys.argv[1:]) or ALL
    if not requested <= ALL:
        sys.exit(f"unknown part(s): {requested - ALL}; choose from {sorted(ALL)}")
    main(requested)

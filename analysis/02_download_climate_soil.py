"""
02 - Download CHELSA v2.1 climate and SoilGrids 2.0 soil layers, clipped to Kenya.

Sources (both free, no login):
  CHELSA v2.1  https://os.zhdk.cloud.switch.ch/chelsav2/  (Karger et al. 2017, 2021)
  SoilGrids 2.0 https://files.isric.org/soilgrids/latest/data/ (Poggio et al. 2021)

Why clip remotely: the global files are 100 MB - 10 GB each. GDAL can read just
the Kenya window over HTTP (/vsicurl/), so we only ever download ~1-30 MB per layer.

What we fetch
  Climate, baseline 1981-2010 and future 2041-2070
    - bioclim bio1-19 plus maize-relevant extras (growing degree days etc.)
      that exist for both periods
    - monthly pr, tasmax, tasmin (for long-rains MAM / short-rains OND totals
      and heat stress)
    - future: 5 GCMs x SSP1-2.6, SSP3-7.0, SSP5-8.5 (CHELSA has no SSP2-4.5)
  Soil (250 m, mean prediction), depths 0-5, 5-15, 15-30 cm
    - bdod, cec, cfvo, clay, nitrogen, phh2o, sand, silt, soc

Values are saved exactly as stored at the source (no unit conversion here):
CHELSA and SoilGrids both use integer scaling (e.g. CHELSA temperature in 0.1 K,
SoilGrids pH x10). Any scale/offset in the source is copied into the output file,
and conversion to real units happens in the preprocessing script.

Output: data/chelsa/..., data/soilgrids/...  and outputs/tables/02_download_manifest.csv
Safe to re-run: finished files are skipped.
"""
import csv
import importlib.util
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# This PC has PostGIS installed, which sets PROJ_LIB/GDAL_DATA to its own older
# copies. Point GDAL/PROJ at the data bundled with rasterio instead, otherwise
# coordinate transformations fail with "proj.db ... from another PROJ installation".
_rio = Path(importlib.util.find_spec("rasterio").origin).parent
os.environ["PROJ_LIB"] = os.environ["PROJ_DATA"] = str(_rio / "proj_data")
os.environ["GDAL_DATA"] = str(_rio / "gdal_data")

import rasterio  # noqa: E402  (must come after the environment fix above)
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[1]
# Kenya extent (GADM 4.1: lon 33.9-41.9, lat -4.7-5.0) plus ~0.4 deg buffer, so
# later resampling and focal statistics are not affected by edge effects.
BBOX = (33.5, -5.1, 42.3, 5.4)  # west, south, east, north (EPSG:4326)

CHELSA = "https://os.zhdk.cloud.switch.ch/chelsav2/"
CLIM = "GLOBAL/climatologies/"
GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]
SSPS = ["ssp126", "ssp370", "ssp585"]
MONTHLY = ["pr", "tasmax", "tasmin"]
BIO_WANTED = [f"bio{i}" for i in range(1, 20)] + [
    "gdd10", "gsl", "gsp", "gst", "ngd10", "fcf", "scd"]

SOIL = "https://files.isric.org/soilgrids/latest/data/"
SOIL_VARS = ["bdod", "cec", "cfvo", "clay", "nitrogen", "phh2o", "sand", "silt", "soc"]
SOIL_DEPTHS = ["0-5cm", "5-15cm", "15-30cm"]

GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="5",
                CPL_VSIL_CURL_CACHE_SIZE="200000000")


def list_keys(prefix):
    """List object names under a folder of the CHELSA bucket (S3-style listing)."""
    xml = urllib.request.urlopen(f"{CHELSA}?prefix={prefix}", timeout=60).read().decode()
    return re.findall(r"<Key>([^<]+)</Key>", xml)


def bio_name(key):
    """CHELSA_bio1_1981-2010_V.2.1.tif -> bio1"""
    return Path(key).name.split("_")[1]


def build_jobs():
    jobs = []  # (url, output path)
    base = f"{CLIM}1981-2010/"
    base_bio = {bio_name(k): k for k in list_keys(base + "bio/")}
    fut_bio = {bio_name(k) for k in list_keys(f"{CLIM}2041-2070/{GCMS[0]}/{SSPS[0]}/bio/")}
    bio_vars = [v for v in BIO_WANTED if v in base_bio and v in fut_bio]
    print("Bioclim variables available for both periods:", ", ".join(bio_vars))

    # Baseline
    for v in bio_vars:
        jobs.append((CHELSA + base_bio[v], ROOT / "data/chelsa/1981-2010/bio" / Path(base_bio[v]).name))
    for var in MONTHLY:
        for k in list_keys(f"{base}{var}/"):
            jobs.append((CHELSA + k, ROOT / f"data/chelsa/1981-2010/{var}" / Path(k).name))

    # Future
    for gcm in GCMS:
        for ssp in SSPS:
            folder = f"{CLIM}2041-2070/{gcm}/{ssp}/"
            out = ROOT / f"data/chelsa/2041-2070/{gcm}/{ssp}"
            for k in list_keys(folder + "bio/"):
                if bio_name(k) in bio_vars:
                    jobs.append((CHELSA + k, out / "bio" / Path(k).name))
            for var in MONTHLY:
                for k in list_keys(f"{folder}{var}/"):
                    jobs.append((CHELSA + k, out / var / Path(k).name))

    # Soil
    for var in SOIL_VARS:
        for d in SOIL_DEPTHS:
            name = f"{var}_{d}_mean"
            jobs.append((f"{SOIL}{var}/{name}.vrt", ROOT / f"data/soilgrids/{name}.tif"))
    return jobs


def clip(url, out_path):
    """Read only the Kenya window of a remote raster and save it as a GeoTIFF."""
    if out_path.exists():
        with rasterio.open(out_path) as s:
            return dict(file=str(out_path.relative_to(ROOT)), url=url, status="skipped",
                        crs=s.crs.to_string(), width=s.width, height=s.height,
                        dtype=s.dtypes[0], nodata=s.nodata, scale=s.scales[0], offset=s.offsets[0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(**GDAL_ENV), rasterio.open("/vsicurl/" + url) as src:
        # SoilGrids uses the Homolosine projection, so convert the lon/lat box to
        # that projection first (densify so the curved edges are covered).
        bounds = BBOX if src.crs.is_geographic else transform_bounds(
            "EPSG:4326", src.crs, *BBOX, densify_pts=50)
        win = from_bounds(*bounds, src.transform).round_offsets().round_lengths()
        data = src.read(1, window=win, boundless=False)
        prof = src.profile.copy()
        for k in ("blockxsize", "blockysize", "tiled", "interleave"):
            prof.pop(k, None)
        prof.update(driver="GTiff", width=data.shape[1], height=data.shape[0],
                    transform=src.window_transform(win), count=1,
                    compress="deflate", predictor=2)
        tmp = out_path.with_suffix(".part.tif")
        with rasterio.open(tmp, "w", **prof) as dst:
            dst.write(data, 1)
            dst.scales, dst.offsets = src.scales[:1], src.offsets[:1]
            dst.update_tags(source_url=url, clipped_bbox_wgs84=str(BBOX),
                            **{f"src_{k}": v for k, v in src.tags().items()})
        tmp.replace(out_path)
        return dict(file=str(out_path.relative_to(ROOT)), url=url, status="downloaded",
                    crs=src.crs.to_string(), width=data.shape[1], height=data.shape[0],
                    dtype=str(data.dtype), nodata=src.nodata,
                    scale=src.scales[0], offset=src.offsets[0])


def clip_with_retry(url, out_path):
    for attempt in range(1, 4):
        try:
            return clip(url, out_path)
        except Exception as e:  # remote reads occasionally time out
            if attempt == 3:
                return dict(file=str(out_path.relative_to(ROOT)), url=url, status=f"FAILED: {e}")
            time.sleep(15 * attempt)


def main():
    jobs = build_jobs()
    print(f"{len(jobs)} layers to fetch\n", flush=True)
    rows, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(clip_with_retry, u, p): p for u, p in jobs}
        for i, f in enumerate(as_completed(futures), 1):
            r = f.result()
            rows.append(r)
            print(f"[{i:4d}/{len(jobs)}] {r['status'][:40]:<12} {r['file']}"
                  f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)

    out = ROOT / "outputs/tables/02_download_manifest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["file", "status", "crs", "width", "height", "dtype", "nodata", "scale", "offset", "url"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["file"]))
    failed = [r for r in rows if r["status"].startswith("FAILED")]
    print(f"\nDone: {len(rows) - len(failed)} ok, {len(failed)} failed. Manifest: {out}")
    for r in failed:
        print("  FAILED:", r["file"], r["status"])


if __name__ == "__main__":
    main()

"""
03 - Download MODIS NDVI (vegetation greenness) and Copernicus DEM (terrain) for Kenya.

Sources (both free, no login):
  MODIS Terra MOD13A1 v6.1, 500 m, 16-day composites (Didan 2021), served as
    cloud-optimised GeoTIFFs by Microsoft Planetary Computer:
    https://planetarycomputer.microsoft.com/dataset/modis-13A1-061
  Copernicus DEM GLO-90 (90 m), (c) DLR e.V. 2010-2014 and (c) Airbus Defence and
    Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA:
    https://registry.opendata.aws/copernicus-dem/

NDVI
  - Years 2012-2021: the 10 years up to and including the 2021 WorldCereal maize
    map, so the vegetation signal describes the same period as the outcome.
  - For each 16-day composite we keep NDVI and its pixel_reliability band
    (0 = good, 1 = marginal, 2 = snow/ice, 3 = cloudy). Cloud masking is done
    in preprocessing, not here, so the raw data stay untouched.
  - MODIS uses a sinusoidal projection in 10x10 degree tiles; Kenya touches tiles
    h21v08, h22v08, h21v09 and h22v09. Each tile is clipped to the Kenya box.
DEM
  - Copernicus GLO-90 1x1 degree tiles covering the Kenya box. Tiles that are all
    ocean do not exist on the server (HTTP 404) and are skipped.

Output: data/modis_ndvi/<tile>/..., data/cop_dem90/...,
        outputs/tables/03_download_manifest.csv
Safe to re-run: finished files are skipped.
"""
import csv
import importlib.util
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# PostGIS on this PC points PROJ/GDAL at older data files; use rasterio's own.
_rio = Path(importlib.util.find_spec("rasterio").origin).parent
os.environ["PROJ_LIB"] = os.environ["PROJ_DATA"] = str(_rio / "proj_data")
os.environ["GDAL_DATA"] = str(_rio / "gdal_data")

import rasterio  # noqa: E402
from rasterio.warp import transform_bounds  # noqa: E402
from rasterio.windows import Window, from_bounds  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BBOX = (33.5, -5.1, 42.3, 5.4)  # same buffered Kenya box as script 02

PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
# Tokens are issued per storage container (account/container), not per dataset name.
PC_TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/modiseuwest/modis-061-cogs"
COLLECTION = "modis-13A1-061"
YEARS = range(2012, 2022)
BANDS = ["500m_16_days_NDVI", "500m_16_days_pixel_reliability"]

DEM_URL = "https://copernicus-dem-90m.s3.amazonaws.com/{n}/{n}.tif"

GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="5")


# ---------------------------------------------------------------- MODIS NDVI
_token = {"value": None, "expires": 0.0}
_token_lock = threading.Lock()


def sas_token():
    """Planetary Computer gives out free, short-lived read tokens; refresh every 30 min."""
    with _token_lock:
        if time.time() > _token["expires"]:
            d = json.load(urllib.request.urlopen(PC_TOKEN, timeout=60))
            _token.update(value=d["token"], expires=time.time() + 30 * 60)
        return _token["value"]


def search_items(year):
    """All Terra (MOD13A1) composites over the Kenya box for one year."""
    body = {"collections": [COLLECTION], "bbox": list(BBOX), "limit": 250,
            "datetime": f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z",
            "query": {"platform": {"eq": "terra"}}}
    req = urllib.request.Request(PC_STAC, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    items = json.load(urllib.request.urlopen(req, timeout=120))["features"]
    # Safety net in case the platform filter is ignored: keep Terra ids only.
    return [it for it in items if it["id"].startswith("MOD13A1")]


def ndvi_jobs():
    # The catalogue can list the same composite twice (a reprocessed version, or a
    # composite spanning New Year returned for both years). Keep one per
    # (date, tile): ids end in a production timestamp, so the largest id is newest.
    latest = {}
    for year in YEARS:
        items = search_items(year)
        print(f"  {year}: {len(items)} tile-composites", flush=True)
        for it in items:
            _, doy, tile = it["id"].split(".")[:3]   # e.g. A2021017, h21v08
            if int(doy[1:5]) in YEARS and it["id"] > latest.get((doy, tile), {"id": ""})["id"]:
                latest[(doy, tile)] = it
    print(f"  {len(latest)} unique date-tile composites", flush=True)
    jobs = []
    for (doy, tile), it in sorted(latest.items()):
        for band in BANDS:
            out = ROOT / "data/modis_ndvi" / tile / f"MOD13A1.{doy}.{tile}_{band}.tif"
            jobs.append(("ndvi", it["assets"][band]["href"], out))
    return jobs


# ---------------------------------------------------------------- DEM
def dem_tile_name(lat, lon):
    ns = f"N{lat:02d}" if lat >= 0 else f"S{-lat:02d}"
    ew = f"E{lon:03d}" if lon >= 0 else f"W{-lon:03d}"
    return f"Copernicus_DSM_COG_30_{ns}_00_{ew}_00_DEM"


def dem_jobs():
    import math
    jobs = []
    # Tiles are named by their south-west corner.
    for lat in range(math.floor(BBOX[1]), math.ceil(BBOX[3])):
        for lon in range(math.floor(BBOX[0]), math.ceil(BBOX[2])):
            n = dem_tile_name(lat, lon)
            jobs.append(("dem", DEM_URL.format(n=n), ROOT / "data/cop_dem90" / f"{n}.tif"))
    return jobs


# ---------------------------------------------------------------- shared
def save_window(kind, url, out_path):
    """Read the part of a remote raster inside the Kenya box and save it."""
    if out_path.exists():
        return dict(file=str(out_path.relative_to(ROOT)), status="skipped", url=url)
    href = f"{url}?{sas_token()}" if kind == "ndvi" else url
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(**GDAL_ENV), rasterio.open("/vsicurl/" + href) as src:
        if kind == "dem":
            win = Window(0, 0, src.width, src.height)  # whole 1x1 degree tile
        else:
            b = transform_bounds("EPSG:4326", src.crs, *BBOX, densify_pts=50)
            win = from_bounds(*b, src.transform).intersection(
                Window(0, 0, src.width, src.height)).round_offsets().round_lengths()
        data = src.read(1, window=win)
        prof = src.profile.copy()
        for k in ("blockxsize", "blockysize", "tiled", "interleave"):
            prof.pop(k, None)
        prof.update(driver="GTiff", width=data.shape[1], height=data.shape[0],
                    transform=src.window_transform(win), count=1,
                    compress="deflate", predictor=2 if data.dtype.kind in "iu" else 3)
        tmp = out_path.with_suffix(".part.tif")
        with rasterio.open(tmp, "w", **prof) as dst:
            dst.write(data, 1)
            dst.scales, dst.offsets = src.scales[:1], src.offsets[:1]
            dst.update_tags(source_url=url)  # without the access token
        tmp.replace(out_path)
        return dict(file=str(out_path.relative_to(ROOT)), status="downloaded", url=url,
                    crs=src.crs.to_string()[:60], width=data.shape[1], height=data.shape[0],
                    dtype=str(data.dtype), nodata=src.nodata, scale=src.scales[0])


def with_retry(kind, url, out_path):
    for attempt in range(1, 4):
        try:
            return save_window(kind, url, out_path)
        except Exception as e:
            msg = str(e)
            if kind == "dem" and ("404" in msg or "does not exist" in msg or "No such file" in msg):
                return dict(file=str(out_path.relative_to(ROOT)), status="no tile (ocean)", url=url)
            if attempt == 3:
                return dict(file=str(out_path.relative_to(ROOT)), status=f"FAILED: {msg[:150]}", url=url)
            time.sleep(15 * attempt)


def main():
    print("Searching Planetary Computer for MODIS composites...", flush=True)
    jobs = dem_jobs() + ndvi_jobs()
    print(f"\n{len(jobs)} files to fetch\n", flush=True)
    rows, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(with_retry, *j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            rows.append(r)
            print(f"[{i:4d}/{len(jobs)}] {r['status'][:40]:<16} {r['file']}"
                  f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)

    out = ROOT / "outputs/tables/03_download_manifest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["file", "status", "crs", "width", "height", "dtype", "nodata", "scale", "url"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["file"]))
    failed = [r for r in rows if r["status"].startswith("FAILED")]
    print(f"\nDone: {len(rows) - len(failed)} ok/skipped, {len(failed)} failed. Manifest: {out}")
    for r in failed:
        print("  FAILED:", r["file"], r["status"])


if __name__ == "__main__":
    main()

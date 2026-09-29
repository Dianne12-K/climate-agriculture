"""
Shared settings and helpers for the numbered analysis scripts (05 onwards).

Import this BEFORE rasterio/geopandas: it fixes the PROJ/GDAL data paths.
"""
import importlib.util
import os
from pathlib import Path

# PostGIS on this PC sets PROJ_LIB/GDAL_DATA to its own older copies, which
# breaks coordinate transformations ("proj.db ... from another PROJ
# installation"). Point GDAL/PROJ at the data bundled with rasterio instead.
_rio = Path(importlib.util.find_spec("rasterio").origin).parent
os.environ["PROJ_LIB"] = os.environ["PROJ_DATA"] = str(_rio / "proj_data")
os.environ["GDAL_DATA"] = str(_rio / "gdal_data")

ROOT = Path(__file__).resolve().parents[1]
DATA, PROCESSED, OUTPUTS = ROOT / "data", ROOT / "processed", ROOT / "outputs"
TABLES, MAPS = OUTPUTS / "tables", OUTPUTS / "maps"

KENYA_FILE = DATA / "gadm41_KEN/gadm41_KEN_0.shp"
COUNTY_FILE = DATA / "gadm41_KEN/gadm41_KEN_1.shp"

# Template grid for all modelling layers: the CHELSA 30 arc-second (~0.93 km)
# grid as clipped in script 02 (EPSG:4326, origin 33.5E 5.4N, 1056 x 1260 cells).
TEMPLATE = DATA / "chelsa/1981-2010/bio/CHELSA_bio1_1981-2010_V.2.1.tif"


def md_table(df, floatfmt=".3f"):
    """Minimal DataFrame -> Markdown table (avoids needing the tabulate package)."""
    def fmt(v):
        return format(v, floatfmt) if isinstance(v, float) else str(v)
    rows = ["| " + " | ".join(map(str, df.columns)) + " |",
            "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def load_counties():
    """Kenya counties (GADM level 1) with an integer id 1..47 (0 = outside Kenya)."""
    import geopandas as gpd
    import numpy as np
    c = gpd.read_file(COUNTY_FILE)[["NAME_1", "geometry"]].rename(columns={"NAME_1": "county"})
    c = c.sort_values("county").reset_index(drop=True)
    c["cid"] = np.arange(1, len(c) + 1, dtype="uint8")
    if (~c.is_valid).any():
        c["geometry"] = c.geometry.make_valid()
    return c


def kenya_mask_on(transform, shape, crs="EPSG:4326"):
    """Boolean mask of cells whose centre lies inside Kenya, for any raster grid."""
    import geopandas as gpd
    from rasterio.features import geometry_mask
    k = gpd.read_file(KENYA_FILE).to_crs(crs)
    return geometry_mask(k.geometry, out_shape=shape, transform=transform, invert=True)

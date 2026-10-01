# Climate-driven maize suitability in Kenya: a data- and model-uncertainty study

Working project for an abstract to **AgMIP11** (International Livestock Research
Institute, Nairobi, 22-26 February 2027). Abstract deadline: **23 October 2026, 11:59 PM ET**.
AgMIP themes addressed: *Model and Data Innovations* (primary), *Focus on Africa*,
*Rethinking Future Pathways (SSPs)*.

## Research question

> How much do the choice of **predictor data** (climate only, + soil, + satellite
> vegetation, + terrain) and **algorithm** (GLM, GAM, random forest, XGBoost) change
> maize suitability maps for Kenya, today and under 2041-2070 climate (CMIP6
> SSP1-2.6, SSP3-7.0, SSP5-8.5)?

| | |
|---|---|
| **Outcome** | Maize share of cropland in each ~1 km cell (ESA WorldCereal 2021, either season), continuous 0-1 |
| **Exposures** | Climate (CHELSA), soil (SoilGrids), vegetation (MODIS NDVI), terrain (Copernicus DEM) |
| **Unit of analysis** | 30 arc-second grid cell (~0.93 km), cells with >= 5% cropland |
| **Validation** | KNBS county maize area (National Agriculture Production Report, Annex 1) |

The model estimates suitability **conditional on land being cropped**: an "absence"
means cropland where maize is not dominant, not unsuitable land.

## Folder layout

```
agmip/
  CLAUDE.md          working rules (workflow: inspect -> propose -> approve -> analyse)
  README.md          this file
  requirements.txt   exact package versions (pip freeze)
  data/              RAW downloads - never modified
  processed/         derived data (outcome, predictors, model table)
  analysis/          numbered scripts, run in order
  outputs/           reports (*.md), maps/, tables/, logs
```

## Setup

Python 3.12 on Windows. The project has its own environment:

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

**PostGIS clash on this PC.** PostgreSQL/PostGIS sets `PROJ_LIB` and `GDAL_DATA` to
its own, older files, which makes rasterio fail with *"proj.db ... from another PROJ
installation"*. Every script (via `analysis/common.py` from script 05 on) points these
variables at rasterio's bundled data before importing it.

## Data sources

All sources are free to download without a login.

| Dataset | Version / period | Resolution | Source | Licence / citation |
|---|---|---|---|---|
| ESA WorldCereal maize + temporary crops | 2021 v100, AEZs 12048, 31114, 36124 | 10 m | [Zenodo 7875105](https://zenodo.org/records/7875105) | CC-BY 4.0; Van Tricht et al. 2023, *ESSD* 15:5491 |
| CHELSA climatologies | v2.1; 1981-2010 and 2041-2070 (GFDL-ESM4, IPSL-CM6A-LR, MPI-ESM1-2-HR, MRI-ESM2-0, UKESM1-0-LL x SSP1-2.6/3-7.0/5-8.5) | 30" (~1 km) | [CHELSA on SWITCH](https://os.zhdk.cloud.switch.ch/chelsav2/) | CC-BY 4.0; Karger et al. 2017, *Sci. Data* 4:170122 |
| SoilGrids | 2.0, mean, 0-5 / 5-15 / 15-30 cm | 250 m | [ISRIC](https://files.isric.org/soilgrids/latest/data/) | CC-BY 4.0; Poggio et al. 2021, *SOIL* 7:217 |
| MODIS NDVI | MOD13A1 v6.1, 16-day, 2012-2021 | 500 m | [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/dataset/modis-13A1-061) | Public domain (NASA); Didan 2021 |
| Copernicus DEM | GLO-90 | 90 m | [AWS open data](https://registry.opendata.aws/copernicus-dem/) | (c) DLR / Airbus, provided under COPERNICUS by the EU and ESA |
| Admin boundaries | GADM 4.1, Kenya levels 0-1 | vector | [gadm.org](https://gadm.org) | free for academic use |
| CHIRPS rainfall | v3.0 monthly, 1991-2021 (Kenya clip) | 0.05 deg (~5 km) | [CHC UCSB](https://data.chc.ucsb.edu/products/CHIRPS/v3.0/) | see CHC terms of use; Funk et al. 2015, *Sci. Data* 2:150066 |
| County maize statistics | KNBS NAPR 2024 (2019-2023) and 2025 (2020-2024), Annex 1 | county | [knbs.or.ke](https://www.knbs.or.ke) | KNBS; administrative data validated with MoALD |

Download manifests with every source URL are in `outputs/tables/02_download_manifest.csv`
and `03_download_manifest.csv`.

## Pipeline

Run from the project folder, e.g. `.venv/Scripts/python.exe analysis/06_prepare_outcome.py`.
Each script writes a Markdown report to `outputs/`.

| # | Script | What it does | Runtime | Report |
|---|---|---|---|---|
| 01 | `01_download_worldcereal.py` | Pulls only the 9 Kenya tiles out of the 7-25 GB Zenodo zips (HTTP range requests, CRC-checked) | ~45 min | log |
| 02 | `02_download_climate_soil.py` | Clips CHELSA (1,019 layers) and SoilGrids (27 layers) to Kenya directly from the servers | ~35 min | manifest |
| 03 | `03_download_ndvi_dem.py` | MODIS NDVI + reliability (920 composites) and Copernicus DEM (111 tiles) | ~15 min | manifest |
| 04 | `04_inspect_worldcereal.py` | Metadata, AEZ coverage/overlap, full-res class counts per county, grid alignment | ~10 min | `04_inspection_worldcereal.md` |
| 05 | `05_inspect_predictors.py` | CRS/grid, nodata, scale factors, plausibility, cloud cover, DEM coverage | ~5 min | `05_inspection_predictors.md` |
| 06 | `06_prepare_outcome.py` | Maize outcome on the 1 km grid | ~10 min | `06_outcome_summary.md` |
| 07 | `07_prepare_predictors.py` | All predictors on the 1 km grid; `python 07_... climate` re-runs one part | ~20 min | `07_predictors_summary.md` |
| 08 | `08_validate_counties.py` | Parses KNBS annex tables and compares with WorldCereal | <1 min | `08_validation_summary.md` |
| 09 | `09_model_comparison.py` | Collinearity, spatial CV, 4 predictor sets x 4 algorithms; `--quick` = smoke test | ~30 min | `09_model_comparison.md` |
| 10 | `10_future_projections.py` | 40-member ensemble per SSP, change maps, uncertainty decomposition, MESS, KNBS check | ~3 min | `10_future_projections.md` |
| 11 | `11_ndvi_leakage_test.py` | Does NDVI see the crop itself? NDVI variants + stratification by cropland share | ~5 min | `11_ndvi_leakage_test.md` |
| 12 | `12_drought_bias_test.py` | Downloads CHIRPS v3 rainfall; tests whether the single 2021 maize year carries a drought imprint | ~5 min | `12_drought_bias_test.md` |

Helpers: `common.py` (paths, PROJ fix, template grid, Markdown tables),
`knbs_parse.py` (reads the rotated KNBS PDF tables), `modeling.py` (the four
algorithms, shared by scripts 09 and 10).

## Decisions and why

Each decision was proposed after inspection and approved before implementation.

**Outcome (script 06)**
1. **Maize = main OR second season.** WorldCereal's two season windows overlap in time
   (in AEZ 12048 the "main" window, Sep 2020-Jun 2021, contains the "second"). Adding
   the seasons would double count 0.51 M ha.
2. **AEZ overlaps (2.3% of Kenya): OR rule**, implemented as the maximum of the tiles
   inside the overlap zone at 1 km (the tiles' 10 m grids are offset by a few metres).
   Only 29 of 94,340 presence labels change if the sum is used instead.
3. **10 m pixels counted into the CHELSA 30" template grid**, so every layer shares
   one grid (EPSG:4326, 1056 x 1260 cells).
4. **Cells with >= 5% cropland** are observations (sensitivity: 2%, 10%). This avoids
   noisy shares in cells with little cropland (small-numbers problem).
5. **Continuous maize share is the main outcome.** Its distribution is almost flat
   between 0 and 1 with no natural break, so any presence threshold is arbitrary;
   presence (share >= 0.3) is kept as a sensitivity check.

**Predictors (script 07)**
6. **CHELSA over WorldClim**: 1981-2010 baseline is much closer to the 2021 outcome than
   WorldClim's 1970-2000. Consequence: **no SSP2-4.5** (CHELSA offers 1-2.6, 3-7.0, 5-8.5).
7. **CHELSA fill values**: the declared nodata is ignored (it is 0 in some future files,
   which would delete real zeros). The fill code is the data type's maximum. 16-bit
   values clipped at the maximum (e.g. UKESM rainfall > 6,553 mm on Mt Elgon) are set to
   the cap; `gdd10` is set to 0 where there are no days above 10 C (alpine cells).
8. **Seasonal climate variables** added for Kenya's bimodal rains: long-rains (MAM) and
   short-rains (OND) rainfall, mean Tmax in each season, months with Tmax > 30 C.
9. **Soil 0-30 cm** thickness-weighted mean; **available water capacity** from sand,
   clay and organic matter (Saxton & Rawls 2006), reduced by coarse fragments.
10. **NDVI**: reliability classes 0-1 only, calendar-month medians 2012-2021, then
    seasonal summaries. Dry-season (Jan-Feb) NDVI is included because it is least
    influenced by the maize crop itself.
11. **Tiles mosaicked with a pixel-count-weighted average** (MODIS, DEM), because the
    Copernicus and CHELSA grids are offset by ~30 m.

**Training data (scripts 08-09)**
12. **Ten counties are excluded from training** where WorldCereal detects < 25% of the
    KNBS 2021 maize area: Nyamira, Kwale, Kilifi, Kisii, Vihiga, Murang'a, Homa Bay,
    Bomet, Lamu, Mandera. These are mostly smallholder highland and coastal systems
    (small, intercropped plots, cloud) where maize is missed, which would create
    **false absences** concentrated in humid climates. The model trained on all
    counties is reported as a sensitivity analysis.
13. **Collinearity**: variables are added in the order of the nested sets and dropped
    if |Spearman rho| > 0.8 with one already chosen, so each set contains the previous.
14. **Spatial block cross-validation** (0.5 deg blocks, 5 folds) is the main evaluation;
    random CV is reported only to show how optimistic it is. The block size matches the
    distance at which the outcome's spatial correlation falls below 0.1 (~55 km).
15. **Algorithms** (`modeling.py`): GLM = fractional logistic regression with squared
    terms; GAM = the same on cubic spline bases (no automatic smoothness selection);
    random forest; XGBoost (logistic objective). All predict a share in 0-1.

**Projections (script 10)**
16. **NDVI is not used for projections**: it has no future equivalent, and freezing it at
    today's values would be wrong. Projection sets: P1 = climate (12 variables),
    P2 = climate + soil + terrain (21); soil and terrain held constant.
17. **Predictors clamped to the training range** before predicting, so no model
    extrapolates its response curves; novel climates are flagged with MESS instead.
18. **Ensemble of 40 members per SSP** (2 sets x 4 algorithms x 5 GCMs); the variance in
    projected change is split into GCM, algorithm, predictor set and interactions.

## Key results so far

**Model comparison (script 09, spatial CV, R2 of maize share)**

| Set | GLM | GAM | RF | XGB |
|---|---|---|---|---|
| S1 climate | 0.16 | 0.15 | 0.34 | 0.31 |
| S2 + soil | 0.18 | 0.19 | 0.35 | 0.33 |
| S3 + NDVI | 0.23 | 0.25 | 0.39 | 0.38 |
| S4 + terrain | 0.24 | 0.26 | 0.39 | 0.39 |

- The algorithm matters more than the data: RF/XGB beat GLM/GAM by 0.13-0.19 in every fold.
- Random CV roughly doubles ML skill (RF R2 0.70 vs 0.35); the optimism is largest for
  the most flexible models.
- NDVI is the only data addition that helps consistently (+0.03 to +0.06, 19 of 20 paired
  folds); soil adds +0.01 to +0.03; terrain adds nothing. The top variable is NDVI
  amplitude, which partly reflects the maize crop cycle itself (possible leakage).
- **Leakage test (script 11):** amplitude carries 57-87% of the NDVI gain; dry-season NDVI
  alone adds only +0.01. Amplitude's raw correlation with maize share rises from 0.11 to
  0.40 with cropland share, but the model's gain does not. Satellite contribution is
  therefore reported as a range: +0.01 (dry-season only) to +0.06 (full NDVI).

**Projections 2041-2070 (script 10)**

- Kenya-wide change in maize share on current cropland is small and negative
  (ensemble median -0.013 / -0.022 / -0.028 for SSP1-2.6 / 3-7.0 / 5-8.5), but members range
  from -0.14 to +0.03.
- Losses concentrate in the western maize belt (Trans Nzoia -0.14 under SSP3-7.0, 90% of
  members agree; Busia, Siaya, Bungoma); gains in cooler highlands (Nyandarua, Laikipia,
  Meru, Nakuru), consistent with an upslope shift under warming.
- **Uncertainty in projected change: algorithm ~50%, GCM ~20%, predictor set ~4%,
  interactions ~25%.** The choice of algorithm contributes more uncertainty than the
  choice of climate model.
- Novel climates (MESS < 0) cover 0.6-7.7% of cropland cells, mainly in the far north-west.
- County check vs KNBS: predicted maize area rho = 0.65 (WorldCereal 0.63). In the excluded
  counties the model does not recover the missing maize (median ratio 0.07 of KNBS),
  because predicted area uses WorldCereal's cropland mask, which also misses these farms.

**Single-year outcome (script 12)**

- 2021 was a typical maize year nationally (KNBS 2.17 M ha; 2019-2024 range 2.11-2.43) and the
  county pattern is stable (rho = 0.97 vs other years); dry pastoral counties had unusually little maize.
- On cropland the 2021 seasons were near normal (CHIRPS 0.97 x 1991-2020 normal). Model errors are
  unrelated to 2021 rainfall (rho -0.03 to -0.04); adding the anomaly adds only +0.013-0.015 R2.
  No evidence of a systematic drought imprint; Laikipia is the one dry county possibly under-estimated.

## Known data issues (see the inspection reports)

- **WorldCereal vs KNBS (2021):** county rank agreement Spearman rho = 0.63; WorldCereal
  total is 61% of KNBS (either season) or 85% (seasons added). KNBS most likely counts
  harvested area over both seasons, WorldCereal physical area, so totals are not expected
  to match. Errors are **spatially structured**: large under-detection in smallholder
  highlands and the coast, over-detection in Nyandarua, Nakuru, Laikipia (likely
  potato/wheat confusion).
- **WorldCereal cropland (~2.5 M ha) is well below FAO arable land (~5.8 M ha)**, since it
  maps temporary crops only and misses small fields.
- **KNBS tables are internally inconsistent by small amounts** (e.g. 2023 Total row
  15,277 ha below the county sum; 2024 headline 2,407,025 vs annex 2,407,245 ha). The
  season definition behind a KNBS "year" is not published.
- **CHELSA rainfall on Mt Elgon reaches 4,800 mm/yr**, likely an orographic overestimate.
- **Climate models disagree on the sign of rainfall change**: long rains -12% (MRI, GFDL)
  to +47% (UKESM) by 2041-2070; warming +0.9 to +2.9 C. UKESM and IPSL are high-sensitivity
  ("hot") models.
- **NDVI partly reflects the maize crop itself**, so it can inflate apparent skill
  (leakage), and it has no future projection. S3/S4 results must be read with this in mind.
- **SoilGrids is itself a model prediction**; its errors propagate. 1.9% of Kenya cells
  have no soil data (lakes).
- **The Copernicus DEM is a surface model** (includes canopy and buildings).

## Methodological issues to report

MAUP (results at 1 km vs county level differ); spatial autocorrelation (handled with
block CV); extrapolation to novel future climates (clamping + MESS, script 10);
conditional suitability (cropland only); label noise in satellite-derived outcomes.

## Deliverables

- `outputs/report.md`: methods, results, limitations, conclusion (workflow step 8).
- `outputs/abstract_draft.md`: AgMIP11 abstract draft 2 (~306 words).
- `outputs/literature_review.md`: 53 verified references, what is new vs established, suggested framing.

## Possible further work

- A second CV block size (e.g. 1 degree) to show the results do not depend on 0.5 degree.
- Cropland-mask sensitivity in the excluded counties (e.g. a second cropland product).
- Hyper-parameter tuning inside the spatial folds.

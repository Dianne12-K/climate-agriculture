# Algorithm choice outweighs climate-model spread in projecting maize suitability in Kenya

*Working report for the AgMIP11 abstract. Generated from scripts 01-11 in `analysis/`;
every number below comes from a file in `outputs/` (cited in brackets).*

## 1. Question

How much do the choice of predictor data (climate, soil, satellite vegetation, terrain)
and of algorithm (GLM, GAM, random forest, XGBoost) change maps of maize suitability in
Kenya, now and for 2041-2070, and how does this compare with the spread between climate
models?

- **Outcome:** maize share of cropland in each 30 arc-second (~0.93 km) cell.
- **Exposures:** 47 candidate predictors from CHELSA, SoilGrids, MODIS NDVI and Copernicus DEM.
- **Unit of analysis:** grid cells with at least 5% cropland.

## 2. Methods

### 2.1 Outcome
- **Source:** ESA WorldCereal 2021 (10 m) maize maps for both seasons and the three
  agro-ecological zones (AEZs) covering Kenya.
- **Maize definition:** a pixel is maize if the main **or** the second-season map says
  so. The two season windows overlap in time, so adding them would double count about
  0.51 M ha.
- **Overlapping AEZ tiles** (2.3% of Kenya) were combined with the same OR rule.
- **Aggregation:** 10 m pixels were counted into the ~1 km CHELSA grid.
- **Observation cells:** those with at least 5% cropland (94,340 cells).
- **Outcome variable:** the continuous maize share of cropland. Its distribution is
  almost flat between 0 and 1, with no natural break [06_outcome_summary.md].

### 2.2 Validation of the outcome
- **Reference data:** county maize area from the KNBS National Agriculture Production
  Report (2024 and 2025 editions, Annex 1). Parsing was verified against the tables'
  own Total rows.
- **Agreement:** WorldCereal ranks counties like KNBS with Spearman ρ = 0.63. Its
  national total is 61% of KNBS, or 85% if the two seasons are added.
- **Under-detection** is concentrated in smallholder highland and coastal counties.
  WorldCereal finds only 2–8% of the KNBS area in Nyamira, Kwale, Kilifi, Kisii,
  Vihiga and Murang'a [08_validation_summary.md].
- **Training exclusion:** ten counties with less than 25% detection were left out of
  training, to avoid false absences in humid climates.
- **Training set:** 86,570 cells after the exclusion.

### 2.3 Predictors
All predictors are on the ~1 km template grid [07_predictors_summary.md].

| Source | Variables |
|---|---|
| CHELSA v2.1, 1981–2010 | 24 bioclimatic variables; long-rains (MAM) and short-rains (OND) rainfall; seasonal Tmax; months with Tmax > 30 °C |
| SoilGrids 2.0 | 0–30 cm means, plus available water capacity (Saxton–Rawls) |
| MODIS MOD13A1, 2012–2021 | Cloud-masked monthly NDVI medians and seasonal summaries |
| Copernicus GLO-90 DEM | Elevation, slope, ruggedness |

Two data problems were corrected before modelling:
- **Inconsistent CHELSA fill codes.** Some files declare nodata = 0, and one variable is
  saturated at its 16-bit maximum. See README decision 7.
- **Collinearity.** Variables were added group by group and dropped if
  |Spearman ρ| > 0.8 with one already chosen. This gave nested sets of 12, 20, 22 and
  23 variables: S1 climate, S2 + soil, S3 + NDVI, S4 + terrain [09_model_comparison.md].

### 2.4 Models and evaluation
Four algorithms predict the share on a 0–1 scale:
- **GLM:** fractional logistic regression with linear and squared terms.
- **GAM:** the same on cubic spline bases.
- **RF:** random forest.
- **XGBoost:** gradient boosting with a logistic objective.

Evaluation:
- **Main evaluation:** 5-fold spatial block cross-validation with 0.5° blocks. The
  block size matches the distance at which the outcome's spatial correlation drops
  below 0.1 (about 55 km; ρ = 0.61 at 5 km).
- **Contrast:** random 5-fold cross-validation.
- **Leakage test:** swaps NDVI variables and stratifies by cropland share [11_ndvi_leakage_test.md].

### 2.5 Projections
- **Predictor sets:**
  - P1: climate only.
  - P2: climate + soil + terrain.
  - NDVI is excluded because it has no future equivalent.
- **Scenarios:** fitted models were applied to CHELSA 2041–2070 for 5 CMIP6 GCMs
  (GFDL-ESM4, IPSL-CM6A-LR, MPI-ESM1-2-HR, MRI-ESM2-0, UKESM1-0-LL) under SSP1-2.6,
  SSP3-7.0 and SSP5-8.5.
- **Ensemble:** 40 members per SSP (2 sets × 4 algorithms × 5 GCMs).
- **Clamping:** predictors were limited to the training range. Novel climates were
  flagged with MESS.
- **Uncertainty decomposition:** the variance of projected change was split, ANOVA-style,
  into GCM, algorithm, predictor set and interactions [10_future_projections.md].

## 3. Results

### 3.1 Current suitability: skill depends more on the algorithm than on the data

Spatial cross-validation, R² (mean of 5 folds; fold SD about 0.10–0.13):

| Set | GLM | GAM | RF | XGB |
|---|---|---|---|---|
| S1 climate | 0.16 | 0.15 | 0.34 | 0.31 |
| S2 + soil | 0.18 | 0.19 | 0.35 | 0.33 |
| S3 + NDVI | 0.23 | 0.25 | 0.39 | 0.38 |
| S4 + terrain | 0.24 | 0.26 | 0.39 | 0.39 |

**Algorithm choice:** RF and XGBoost beat GLM and GAM in every fold, by 0.08–0.27 R²
(RF − GAM).

**Adding data layers** (paired gains over the previous set):

| Layer added | R² gain | Consistency |
|---|---|---|
| Soil | +0.01 to +0.03 | — |
| NDVI | +0.03 to +0.06 | positive in 19 of 20 fold × algorithm pairs |
| Terrain | +0.00 to +0.01 | — |

**Presence/absence check:** AUC for presence (share ≥ 0.3) ranges from 0.72 (GLM, S1)
to 0.83 (RF/XGB, S4).

**Random CV overstates skill.** RF reaches R² 0.70 under random CV, against 0.34 under
spatial CV. The overstatement is 0.32–0.37 for RF/XGBoost and 0.12–0.18 for GLM/GAM.
So random CV exaggerates the advantage of flexible models.

**NDVI leakage test.** NDVI amplitude carries 57–87% of the NDVI gain, and dry-season
NDVI alone adds only +0.006 to +0.014. Amplitude's raw correlation with maize share
rises from 0.11 to 0.40 across cropland-share tertiles, which is consistent with it
partly recording the crop cycle. But the model's gain from amplitude does not rise
with cropland share. We therefore report the satellite contribution as a range:
+0.01 (dry-season NDVI only) to +0.06 (full NDVI).

**Most important variables** (permutation importance, S4): NDVI amplitude, mean annual
temperature (bio1), rainfall seasonality (bio15), short-rains rainfall and dry-season NDVI.

### 3.2 Future suitability 2041–2070
- **Kenya-wide:** the cropland-weighted change in maize share is small and negative.

  | SSP | Ensemble median change | Range across members |
  |---|---|---|
  | SSP1-2.6 | −0.013 | −0.08 to +0.03 |
  | SSP3-7.0 | −0.022 | −0.12 to +0.03 |
  | SSP5-8.5 | −0.028 | −0.14 to +0.03 |

- **Losses** are concentrated in the western maize belt. Under SSP3-7.0, Trans Nzoia
  loses 0.14 with 90% of members agreeing; Busia, Siaya and Bungoma also lose. Twelve
  counties lose more than 0.05.
- **Gains** appear in cooler highlands: Nyandarua, Samburu, Meru, Laikipia and Nakuru.
  That is consistent with an upslope shift under warming.
- **By climate model:** the hot-sensitivity models IPSL-CM6A-LR and UKESM1-0-LL give the
  largest losses.
- **Where the spread in projected change comes from:**

  | Source | Share of variance |
  |---|---|
  | **Algorithm** | **48–54%** |
  | GCM | 20–22% |
  | Predictor set | 3–4% |
  | Interactions | 23–27% |

- **Novel climates** (MESS < 0) affect 0.6–7.7% of cropland cells, mostly in north-west Turkana.

### 3.3 County check
- **Ranking:** predicted county maize area (baseline ensemble × WorldCereal cropland)
  agrees with KNBS at ρ = 0.65, similar to WorldCereal itself (0.63).
- **Excluded counties:** predicted area is still only 7% of KNBS (median), because the
  WorldCereal cropland mask also misses these farms.

### 3.4 Robustness: a single-year outcome
The maize map covers one year (2021), while the climate predictors are 1981–2010
normals. A suitability model learns from differences between places, so one year
works if that year is typical. Two checks:

- **KNBS 2019–2024:**
  - **Nationally:** 2021 was an ordinary year (2.17 M ha; other years 2.11–2.43 M ha).
  - **Pattern:** the county pattern is very stable (2021 vs the mean of the other years:
    ρ = 0.97).
  - **Dry counties:** twelve counties had less than 80% of their usual maize area in 2021,
    mostly dry, largely pastoral ones (Kajiado 18%, Wajir 30%, Turkana 32%, Isiolo 41%,
    Marsabit 50%) [12_drought_bias_test.md].
- **CHIRPS v3 rainfall for the 2021 maize seasons** (Oct–Dec 2020 + Mar–May 2021) against
  the 1991–2020 normal:
  - **On cropland the seasons were near normal:** 0.97 × normal, cropland-weighted, with
    14% of cropland cells below 80%. The 2020–21 drought hit mainly the north-east, where
    there is little cropland.
  - **Model errors are unrelated to 2021 rainfall:** spatial-CV residuals of RF and XGBoost
    (P2 set) show ρ = −0.03 to −0.04 overall and in every rainfall tercile. So drier cells
    do not have systematically less maize than climate normals predict.
  - **Small skill gain from knowing 2021 rainfall:** adding the 2021 anomaly as a predictor
    raises R² by +0.013 (RF, 5/5 folds) and +0.015 (XGBoost, 4/5 folds). This is small and
    may partly reflect spatial information rather than drought.
  - **Laikipia is the exception:** a "normal-year" counterfactual with that model is not
    cleanly interpretable, because suitability also shifts in counties that were wetter
    than normal in 2021. The one dry, marginal county where it suggests a sizeable
    under-estimate is Laikipia (72% of normal rain; +0.19 maize share).
- **Conclusion of the check:** no evidence that the 2021 snapshot systematically biased
  the outcome on cropland. The single year remains a limitation (below).

## 4. Limitations and methodological issues

1. **Label errors in the outcome.** Satellite-derived maize maps miss smallholder,
   intercropped maize and over-detect in parts of the Rift Valley. Leaving out ten
   counties removes the worst false absences, but it also drops those climates from
   training.
2. **Conditional suitability.** The model estimates maize dominance *given* cropland,
   using WorldCereal's cropland mask, which covers about 2.5 M ha against about 5.8 M ha
   of FAO arable land. It says nothing about land that is not currently cropped.
3. **The outcome also reflects socio-economic factors.** Maize share partly reflects
   markets, policy and farm management, not only biophysical suitability. The model
   explains about 39% of the variation.
4. **KNBS and WorldCereal measure different things.** KNBS reports administrative,
   probably harvested, area without a published season rule; WorldCereal gives physical
   area. KNBS tables also contain small internal inconsistencies.
5. **Scale (MAUP).** Results at 1 km and county level differ, and the validation is at
   county level (47 units, small numbers).
6. **Spatial autocorrelation.** Handled with block CV, but the fold-to-fold SD is large
   (about 0.1 R²). Differences between sets are only interpretable as paired gains.
7. **NDVI** partly records the crop (section 3.1) and cannot be projected. The
   projection sets therefore omit it.
8. **Climate inputs.**
   - CHELSA probably overestimates orographic rainfall (up to 4,800 mm/yr on Mt Elgon).
   - GCMs disagree on the sign of long-rains change (−12% to +47%).
   - UKESM and IPSL run hot.
   - There is no SSP2-4.5.
9. **Model specification.**
   - The GAM approximation has no automatic smoothness selection.
   - Clamping makes response curves flat outside the training range.
   - Only one block size and one set of hyper-parameters were tested.
10. **Static inputs.** Soil and terrain are held constant; CO₂ fertilisation, adaptation
    (new varieties, planting dates) and irrigation are not represented.
11. **Single-year outcome and space-for-time.** The maize map is one year (2021). Checks
    against KNBS 2019–2024 and CHIRPS rainfall show no systematic drought imprint on
    cropland (section 3.4). But a second year of maize maps is not available, and dry
    pastoral counties had unusually little maize in 2021. More fundamentally, projections
    assume the spatial relationship between climate and maize seen today holds in
    2041–2070 (space-for-time substitution). This cannot be tested with six years of
    county statistics.

## 5. Conclusion

For Kenyan maize, the choice of statistical algorithm creates about 2.5 times more
uncertainty in projected suitability change than the choice of climate model. Adding
satellite, soil or terrain data changes little. Suitability-based climate-impact studies
should therefore report algorithm ensembles, not only GCM ensembles. They should also use
spatial cross-validation, since random CV roughly doubles the apparent skill of machine
learning. Satellite-derived crop maps can train such models, but only after checking
them against ground statistics, because their errors are spatially structured.

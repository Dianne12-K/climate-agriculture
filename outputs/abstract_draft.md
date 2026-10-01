# AgMIP11 abstract - draft 2

**Theme:** 3. Model and Data Innovations (secondary: 1. Focus on Africa; 4. Rethinking Future Pathways)

**Title:** Algorithm choice outweighs climate-model spread in projecting maize suitability shifts in Kenya

**Abstract (~300 words; check the submission portal for the word limit)**

Machine-learning suitability models are increasingly used to map where crops may gain
or lose climatic suitability. In ecology, the choice of distribution-modelling algorithm
is a known major source of projection uncertainty, but this has rarely been quantified for
crop suitability. We asked how much algorithm and predictor-data choices contribute
relative to climate-model spread.

We trained models on ESA WorldCereal 2021 maize maps, aggregated to maize share of
cropland at ~1 km for 94,340 Kenyan cells. First, we validated the maps against county
statistics from the Kenya National Bureau of Statistics. WorldCereal ranked counties
well (Spearman ρ = 0.63) but detected under 10% of reported maize in several smallholder
highland and coastal counties. We therefore excluded ten low-detection counties from
training to avoid false absences.

We compared four algorithms (GLM, GAM, random forest, XGBoost) across four nested
predictor sets: CHELSA climate, then adding SoilGrids soil, MODIS NDVI and terrain.
Models were evaluated with spatial block cross-validation. We then projected them to
2041-2070 using five CMIP6 models under SSP1-2.6, SSP3-7.0 and SSP5-8.5, giving 40
ensemble members per scenario.

Algorithm choice dominated skill. Tree ensembles reached R² 0.31-0.39, against
0.15-0.26 for GLM and GAM. Adding soil, satellite and terrain data together added
0.05-0.10. A leakage test showed that part of the NDVI gain reflects the crop itself.
Random cross-validation roughly doubled apparent machine-learning skill (R² 0.70 vs
0.35).

Projected changes were small and negative nationally, with a median change in maize
share of -0.01 to -0.03. Losses concentrated in the western maize belt (Trans Nzoia
-0.14 under SSP3-7.0, 90% member agreement), with gains in cooler highlands. Algorithm
choice explained about half of the variance in projected change, climate models 20-22%
and predictor sets 3-4%.

Suitability projections should therefore sample algorithms as systematically as climate
models, be evaluated with spatial cross-validation, and use satellite crop maps only
after ground validation.

---

**Notes for revision**
- Word count of the abstract body: check before submitting (target the portal limit).
- The numbers are from `outputs/report.md`; re-check them if any script is re-run.
- Author list and affiliations to add.
- Consider whether to frame the result as "algorithm > GCM" (strong claim) or as
  "algorithm uncertainty is comparable to or larger than GCM uncertainty" (safer), given the
  single study region and a statistical rather than process-based crop model.

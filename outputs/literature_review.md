# Literature review: positioning the Kenya maize-suitability study

*Compiled 2026-10-01 from three searches (uncertainty partitioning; crop suitability in
East Africa; methods). 53 papers. Every DOI was checked against Crossref, Europe PMC,
OpenAlex or the publisher. The verification level is marked per paper; read the full
text of anything marked M or S before citing a specific number from it.*

**Verification key:** **A** = finding read in the abstract/record · **M** = DOI and
citation verified, finding from secondary knowledge · **S** = DOI verified, finding
from a search snippet only.

## 1. Bottom line

**"Algorithm choice outweighs climate-model spread" is not new as a general result.**
- **In ecology** it has been shown repeatedly since 2006: Pearson 2006; Diniz-Filho 2009;
  Buisson 2010; Garcia 2012; Watling 2015; Thuiller 2019; Brodie 2022.
- **In process-based crop modelling**, the crop model often contributes as much as or
  more than the GCM: Asseng 2013; Müller 2021, especially for maize.

**For crop suitability it is nearly untested.**
- The only formal partitioning found is Jiang et al. 2022: temperate winter wheat in
  China, where the suitability model was the largest of four factors (~20%).
- No study was found for African or tropical maize, nor any that partitions algorithm,
  predictor set and GCM together.
- None was found that trains machine-learning suitability models on wall-to-wall
  satellite crop maps (WorldCereal) for Africa.

**Recommended framing:** the paper *transfers an established ecological lesson to crop
suitability in Africa, and quantifies it*. It does not discover it. It also adds three
genuinely new pieces of evidence about using satellite crop maps as training labels.

**The abstract needs one change.** The current opening, "Uncertainty is usually reported
only as the spread between climate models", is contradicted by the ecology literature.
A safer opening would be: *"In ecology, the choice of distribution-modelling algorithm
is known to be a major source of projection uncertainty, but this has rarely been
quantified for crop suitability."*

## 2. What is established vs what is new

| Our finding | Status | Key references |
|---|---|---|
| Algorithm explains more projection variance than GCMs | **Established** in ecology; **new for tropical/African crop suitability** | Diniz-Filho 2009; Buisson 2010; Garcia 2012; Thuiller 2019; Jiang 2022 (only crop precedent) |
| Predictor set (soil, NDVI, terrain) adds only 3–4% of variance | **New as a partitioned factor** | none found |
| Random CV roughly doubles ML skill vs spatial CV | Established in principle; **our measured size for crop suitability is new** | Roberts 2017; Ploton 2020; Meyer 2018, 2019 |
| WorldCereal under-detects maize in smallholder highland/coastal Kenya (< 10% of KNBS) | Smallholder mapping problems are established; **a Kenya county-level WorldCereal validation was not found** | Van Tricht 2023; Kerner 2024; Jin 2019; Lesiv 2019 |
| Errors in satellite labels are spatially structured and act as false absences | Label noise is established; **the structured, climate-correlated nature in a suitability context is new** | Pelletier 2017; Fernandes 2019 |
| NDVI amplitude partly encodes the crop (leakage) | General ML leakage is established; **for suitability models, not found** | Kapoor & Narayanan 2023; Meyer 2019 (closest) |
| Losses in western Kenya, gains in cooler highlands | **Consistent** with earlier MaxEnt/DSSAT studies | Ojara 2021; Thornton 2009; Bunn 2015; Wakjira 2024; Kogo 2019 |
| GCMs disagree on the sign of long-rains change | Established ("East African paradox") | Lyon & DeWitt 2012; Rowell 2015; Wainwright 2019; Tierney 2015 |
| Single-year labels with climate normals (space-for-time) | Established assumption with known critiques | Pickett 1989; Blois 2013; Damgaard 2019 |

## 3. How our results compare

| Study | Method | Comparable finding | Agreement with ours |
|---|---|---|---|
| Buisson et al. 2010 | 7 SDMs × 3 GCMs × 4 scenarios, fish | SDM algorithm the largest source, then GCM | Same ranking |
| Diniz-Filho et al. 2009 | ANOVA partitioning, 3,837 birds | Method > climate model > interaction | Same ranking and same design |
| Jiang et al. 2022 | Wheat, China; crop model, GCM, SDM, scenario | SDM the largest factor (~20%) | Same direction; our algorithm share is larger (~50%) |
| Müller et al. 2021 | GGCMI, global | Crop-model variance dominates for maize early in the century | Same message for process models |
| Ojara et al. 2021 | MaxEnt, 8 CMIP5 GCMs, 2041–2060 | 20–40% suitability loss in parts of western Kenya | Agrees with our western-belt losses |
| Thornton et al. 2009 (S) | DSSAT maize | Gains in tropical highlands, losses in semi-arid areas | Agrees with our highland gains |
| Kogo et al. 2019 | MaxEnt, Kenya, CMIP5 | Redistribution rather than collapse | Agrees: small national change, large local shifts |
| Estes et al. 2013 | Empirical vs mechanistic, South Africa | Empirical models project larger maize losses | Warns that our statistical models may be pessimistic |

## 4. References

### 4.1 Uncertainty partitioning
1. **A** Buisson L, Thuiller W, Casajus N, Lek S, Grenouillet G (2010). Uncertainty in ensemble forecasting of species distribution. *Global Change Biology* 16:1145–1157. https://doi.org/10.1111/j.1365-2486.2009.02000.x
2. **A** Diniz-Filho JAF, Bini LM, Rangel TF, et al. (2009). Partitioning and mapping uncertainties in ensembles of forecasts of species turnover under climate change. *Ecography* 32:897–906. https://doi.org/10.1111/j.1600-0587.2009.06196.x
3. **A** Garcia RA, Burgess ND, Cabeza M, Rahbek C, Araújo MB (2012). Exploring consensus in 21st century projections of climatically suitable areas for African vertebrates. *Global Change Biology* 18:1253–1269. https://doi.org/10.1111/j.1365-2486.2011.02605.x
4. **S** Watling JI, Brandt LA, Bucklin DN, et al. (2015). Performance metrics and variance partitioning reveal sources of uncertainty in species distribution models. *Ecological Modelling* 309–310:48–59. https://doi.org/10.1016/j.ecolmodel.2015.03.017 (the "~70% algorithm" figure is from a snippet; check it)
5. **A** Thuiller W, Guéguen M, Renaud J, Karger DN, Zimmermann NE (2019). Uncertainty in ensembles of global biodiversity scenarios. *Nature Communications* 10:1446. https://doi.org/10.1038/s41467-019-09519-w
6. **A** Pearson RG, Thuiller W, Araújo MB, et al. (2006). Model-based uncertainty in species range prediction. *Journal of Biogeography* 33:1704–1711. https://doi.org/10.1111/j.1365-2699.2006.01460.x
7. **A** Brodie S, Smith JA, Muhling BA, et al. (2022). Recommendations for quantifying and reducing uncertainty in climate projections of species distributions. *Global Change Biology* 28:6586–6601. https://doi.org/10.1111/gcb.16371
8. **A** Jiang T, Wang B, Xu X, et al. (2022). Identifying sources of uncertainty in wheat production projections with consideration of crop climatic suitability under future climate. *Agricultural and Forest Meteorology* 319:108933. https://doi.org/10.1016/j.agrformet.2022.108933 (**closest precedent; read in full**)
9. **A** Estes LD, Beukes H, Bradley BA, et al. (2013). Projected climate impacts to South African maize and wheat production in 2055: a comparison of empirical and mechanistic modeling approaches. *Global Change Biology* 19:3762–3774. https://doi.org/10.1111/gcb.12325
10. **A** Dale A, Fant C, Strzepek K, et al. (2017). Climate model uncertainty in impact assessments for agriculture: a multi-ensemble case study on maize in sub-Saharan Africa. *Earth's Future* 5:337–353. https://doi.org/10.1002/2017EF000539
11. **A** Asseng S, Ewert F, Rosenzweig C, et al. (2013). Uncertainty in simulating wheat yields under climate change. *Nature Climate Change* 3:827–832. https://doi.org/10.1038/nclimate1916
12. **A** Bassu S, Brisson N, Durand JL, et al. (2014). How do various maize crop models vary in their responses to climate change factors? *Global Change Biology* 20:2301–2320. https://doi.org/10.1111/gcb.12520
13. **A/S** Rosenzweig C, Elliott J, Deryng D, et al. (2014). Assessing agricultural risks of climate change in the 21st century in a global gridded crop model intercomparison. *PNAS* 111:3268–3273. https://doi.org/10.1073/pnas.1222463110 (the "crop-model range > GCM range" claim is from a snippet; check it)
14. **A** Müller C, Franke J, Jägermeyr J, et al. (2021). Exploring uncertainties in global crop yield projections in a large ensemble of crop models and CMIP5 and CMIP6 climate scenarios. *Environmental Research Letters* 16:034040. https://doi.org/10.1088/1748-9326/abd8fc
15. **A** Jägermeyr J, Müller C, Ruane AC, et al. (2021). Climate impacts on global agriculture emerge earlier in new generation of climate and crop models. *Nature Food* 2:873–885. https://doi.org/10.1038/s43016-021-00400-y
16. **A** Wang B, Feng P, Liu L, et al. (2020). Sources of uncertainty for wheat yield projections under future climate are site-specific. *Nature Food* 1:720–728. https://doi.org/10.1038/s43016-020-00181-w

### 4.2 Crop suitability and climate change, East Africa
17. **A** Kogo BK, Kumar L, Koech R, Kariyawasam CS (2019). Modelling climate suitability for rainfed maize cultivation in Kenya using a maximum entropy (MaxENT) approach. *Agronomy* 9:727. https://doi.org/10.3390/agronomy9110727
18. **A** Ojara MA, Yunsheng L, Ongoma V, et al. (2021). Projected changes in East African climate and its impacts on climatic suitability of maize production areas by the mid-twenty-first century. *Environmental Monitoring and Assessment* 193:831. https://doi.org/10.1007/s10661-021-09547-4
19. **M** Mumo L, Yu J, Ojara M, Lukorito C, Kerandi N (2021). Assessing changes in climate suitability and yields of maize and sorghum crops over Kenya in the twenty-first century. *Theoretical and Applied Climatology* 146:381–394. https://doi.org/10.1007/s00704-021-03718-6 (findings not yet read)
20. **S** Thornton PK, Jones PG, Alagarswamy G, Andresen J (2009). Spatial variation of crop yield response to climate change in East Africa. *Global Environmental Change* 19:54–65. https://doi.org/10.1016/j.gloenvcha.2008.08.005
21. **S** Jones PG, Thornton PK (2003). The potential impacts of climate change on maize production in Africa and Latin America in 2055. *Global Environmental Change* 13:51–59. https://doi.org/10.1016/S0959-3780(02)00090-0
22. **A** Cairns JE, Hellin J, Sonder K, et al. (2013). Adapting maize production to climate change in sub-Saharan Africa. *Food Security* 5:345–360. https://doi.org/10.1007/s12571-013-0256-x
23. **S** Rippke U, Ramirez-Villegas J, Jarvis A, et al. (2016). Timescales of transformational climate change adaptation in sub-Saharan African agriculture. *Nature Climate Change* 6:605–609. https://doi.org/10.1038/nclimate2947
24. **S** Ramirez-Villegas J, Thornton PK (2015). Climate change impacts on African crop production. CCAFS Working Paper 119. https://hdl.handle.net/10568/66560 (grey literature)
25. **A** Davenport F, Funk C, Galu G (2018). How will East African maize yields respond to climate change and can agricultural development mitigate this response? *Climatic Change* 147:491–506. https://doi.org/10.1007/s10584-018-2149-7
26. **A** Wang T, Dong J (2026). Global crop suitability datasets for 17 crops under present (2024) and future climate scenarios (2041–2100). *Scientific Data* 13:691. https://doi.org/10.1038/s41597-026-06688-4 (closest methodological analogue: RF on remote-sensing crop layers)
27. **A** Bunn C, Läderach P, Ovalle Rivera O, Kirschke D (2015). A bitter cup: climate change profile of global production of Arabica and Robusta coffee. *Climatic Change* 129:89–101. https://doi.org/10.1007/s10584-014-1306-x
28. **A** Wakjira MT, Peleg N, Six J, Molnár P (2024). Current and future cropland suitability for cereal production across the rainfed agricultural landscapes of Ethiopia. *Agricultural and Forest Meteorology* 358:110262. https://doi.org/10.1016/j.agrformet.2024.110262
29. **A** Kogo BK, Langat PK (2026). Spatial dynamics of climate-driven suitability for Africa's rainfed staple crops. *Land* 15:725. https://doi.org/10.3390/land15050725

### 4.3 East African climate paradox
30. **A** Lyon B, DeWitt DG (2012). A recent and abrupt decline in the East African long rains. *Geophysical Research Letters* 39:L02702. https://doi.org/10.1029/2011GL050337
31. **A** Rowell DP, Booth BBB, Nicholson SE, Good P (2015). Reconciling past and future rainfall trends over East Africa. *Journal of Climate* 28:9768–9788. https://doi.org/10.1175/JCLI-D-15-0140.1
32. **A** Wainwright CM, Marsham JH, Keane RJ, et al. (2019). 'Eastern African Paradox' rainfall decline due to shorter not less intense Long Rains. *npj Climate and Atmospheric Science* 2:34. https://doi.org/10.1038/s41612-019-0091-7
33. **A** Tierney JE, Ummenhofer CC, deMenocal PB (2015). Past and future rainfall in the Horn of Africa. *Science Advances* 1:e1500682. https://doi.org/10.1126/sciadv.1500682

### 4.4 Spatial cross-validation and extrapolation
34. **M** Roberts DR, Bahn V, Ciuti S, et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40:913–929. https://doi.org/10.1111/ecog.02881
35. **A** Ploton P, Mortier F, Réjou-Méchain M, et al. (2020). Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nature Communications* 11:4540. https://doi.org/10.1038/s41467-020-18321-y
36. **M** Meyer H, Reudenbach C, Hengl T, Katurji M, Nauss T (2018). Improving performance of spatio-temporal machine learning models using forward feature selection and target-oriented validation. *Environmental Modelling & Software* 101:1–9. https://doi.org/10.1016/j.envsoft.2017.12.001
37. **M** Meyer H, Reudenbach C, Wöllauer S, Nauss T (2019). Importance of spatial predictor variable selection in machine learning applications. *Ecological Modelling* 411:108815. https://doi.org/10.1016/j.ecolmodel.2019.108815
38. **M** Valavi R, Elith J, Lahoz-Monfort JJ, Guillera-Arroita G (2019). blockCV: an R package for generating spatially or environmentally separated folds for k-fold cross-validation of species distribution models. *Methods in Ecology and Evolution* 10:225–232. https://doi.org/10.1111/2041-210X.13107
39. **M** Wadoux AMJ-C, Heuvelink GBM, de Bruin S, Brus DJ (2021). Spatial cross-validation is not the right way to evaluate map accuracy. *Ecological Modelling* 457:109692. https://doi.org/10.1016/j.ecolmodel.2021.109692 (counterpoint: present our spatial-CV R² as a conservative bound)
40. **M** Meyer H, Pebesma E (2021). Predicting into unknown space? Estimating the area of applicability of spatial prediction models. *Methods in Ecology and Evolution* 12:1620–1633. https://doi.org/10.1111/2041-210X.13650
41. **M** Elith J, Kearney M, Phillips S (2010). The art of modelling range-shifting species. *Methods in Ecology and Evolution* 1:330–342. https://doi.org/10.1111/j.2041-210X.2010.00036.x (MESS)

### 4.5 Satellite crop maps, smallholder systems and label noise
42. **A** Van Tricht K, Degerickx J, Gilliams S, et al. (2023). WorldCereal: a dynamic open-source system for global-scale, seasonal, and reproducible crop and irrigation mapping. *Earth System Science Data* 15:5491–5515. https://doi.org/10.5194/essd-15-5491-2023 (Africa has the lowest accuracy)
43. **A** Kerner H, Nakalembe C, Yang A, et al. (2024). How accurate are existing land cover maps for agriculture in Sub-Saharan Africa? *Scientific Data* 11:486. https://doi.org/10.1038/s41597-024-03306-z
44. **A** Jin Z, Azzari G, You C, et al. (2019). Smallholder maize area and yield mapping at national scales with Google Earth Engine. *Remote Sensing of Environment* 228:115–128. https://doi.org/10.1016/j.rse.2019.04.016 (Kenya maize accuracy 63%)
45. **A** Burke M, Lobell DB (2017). Satellite-based assessment of yield variation and its determinants in smallholder African systems. *PNAS* 114:2189–2194. https://doi.org/10.1073/pnas.1616919114
46. **A** Nakalembe C, Kerner H (2023). Considerations for AI-EO for agriculture in Sub-Saharan Africa. *Environmental Research Letters* 18:041002. https://doi.org/10.1088/1748-9326/acc476
47. **A** Lesiv M, Laso Bayas JC, See L, et al. (2019). Estimating the global distribution of field size using crowdsourcing. *Global Change Biology* 25:174–186. https://doi.org/10.1111/gcb.14492
48. **A** Pelletier C, Valero S, Inglada J, et al. (2017). Effect of training class label noise on classification performances for land cover mapping with satellite image time series. *Remote Sensing* 9:173. https://doi.org/10.3390/rs9020173
49. **A** Fernandes RF, Scherrer D, Guisan A (2019). Effects of simulated observation errors on the performance of species distribution models. *Diversity and Distributions* 25:400–413. https://doi.org/10.1111/ddi.12868
50. **A** Kapoor S, Narayanan A (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4:100804. https://doi.org/10.1016/j.patter.2023.100804

### 4.6 Space-for-time substitution
51. **A** Blois JL, Williams JW, Fitzpatrick MC, Jackson ST, Ferrier S (2013). Space can substitute for time in predicting climate-change effects on biodiversity. *PNAS* 110:9374–9379. https://doi.org/10.1073/pnas.1220228110
52. **A** Damgaard C (2019). A critique of the space-for-time substitution practice in community ecology. *Trends in Ecology & Evolution* 34:416–421. https://doi.org/10.1016/j.tree.2019.01.013
53. **M** Pickett STA (1989). Space-for-time substitution as an alternative to long-term studies. In *Long-Term Studies in Ecology*, Springer, pp. 110–135. https://doi.org/10.1007/978-1-4615-7358-6_5

## 5. Reading list before writing the paper

Read these in full; the numbers we would quote are not all in the abstracts:

1. Jiang et al. 2022: the closest precedent; compare their design and shares with ours.
2. Diniz-Filho et al. 2009 and Buisson et al. 2010: exact variance shares; the design we mirror.
3. Watling et al. 2015: confirm the ~70% algorithm figure.
4. Müller et al. 2021: maize-specific crop-model vs GCM shares by period.
5. Ojara et al. 2021, Kogo et al. 2019 and Mumo et al. 2021: Kenya maps to compare region by region.
6. Kerner et al. 2024 and Van Tricht et al. 2023: accuracy numbers for the label-error argument.
7. Wadoux et al. 2021: how to present spatial-CV skill (conservative bound).

## 6. Implications for the analysis

- The ecology literature (Thuiller 2019; Brodie 2022) shows the algorithm share grows in
  novel climates. **Report the variance shares separately for MESS-novel vs analogue cells.**
  The data already exist in script 10.
- Estes et al. 2013 found that empirical models are more pessimistic than mechanistic ones.
  **The GGCMI comparison (process models for Kenya) is now even more important.**
- **Add Meyer & Pebesma's area of applicability** alongside MESS, because reviewers in this
  field expect it.

"""
08 - Validate the WorldCereal maize outcome against KNBS county statistics.

Source: KNBS National Agriculture Production Report (NAPR), Annex 1
        "Area and Production of Maize by County"
          2025 edition (2020-2024), PDF pages 186-187
          2024 edition (2019-2023), PDF pages 114-115
        The annex tables are printed rotated; see analysis/knbs_parse.py.

Parsing checks
  - every county row sum must equal the table's own "Total" row
  - national totals compared with the report's headline figures
  - the same year in both editions -> size of KNBS revisions

Comparison (2021, the WorldCereal year)
  KNBS reports (most likely) HARVESTED area over the year, so a field harvested
  in both rainy seasons may count twice. WorldCereal gives PHYSICAL area. We
  therefore compare KNBS with two WorldCereal versions:
    - either-season maize area (physical area, our outcome definition)
    - main + second season area added (closer to harvested area)
  What matters most for the suitability model is whether WorldCereal puts the
  maize in the right counties, i.e. the correlation, more than matching totals.

Outputs: processed/knbs/knbs_maize_county.csv
         outputs/tables/08_knbs_parse_checks.csv, 08_knbs_revisions.csv,
         outputs/tables/08_validation_county_2021.csv, 08_validation_metrics.csv
         outputs/maps/08_validation_scatter.png, 08_validation_ratio_map.png
         outputs/08_validation_summary.md
"""
import common  # noqa: F401  (sets PROJ/GDAL paths; must be first)
from common import DATA, MAPS, OUTPUTS, PROCESSED, TABLES, COUNTY_FILE, md_table
from knbs_parse import parse_annex

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

EDITIONS = {
    "NAPR2025": dict(file=DATA / "knbs/National-Agriculture-Production-Report-2025.pdf",
                     pages=[186, 187], first_year=2020,
                     headline={2020: 2_171_695, 2021: 2_168_603, 2022: 2_113_520,
                               2023: 2_430_014, 2024: 2_407_025}),
    "NAPR2024": dict(file=DATA / "knbs/National-Agriculture-Production-Report-2024.pdf",
                     pages=[114, 115], first_year=2019, headline={}),
}
PRIMARY = "NAPR2025"
YEAR = 2021
# KNBS spelling -> GADM 4.1 NAME_1 (only names that differ)
NAME_MAP = {"Elgeyo Marakwet": "Elgeyo-Marakwet", "Tharaka Nithi": "Tharaka-Nithi", "Murang'a": "Murang'a"}


def load_knbs():
    frames, checks = [], []
    gadm = set(gpd.read_file(COUNTY_FILE).NAME_1)
    for ed, cfg in EDITIONS.items():
        rows, _ = parse_annex(cfg["file"], cfg["pages"], cfg["first_year"])
        df = pd.DataFrame(rows).drop(columns="page")
        n_before = len(df)
        df = df.drop_duplicates()  # the 2024 edition prints part of the table twice
        if df.duplicated(["county", "year"]).any():
            raise ValueError(f"{ed}: conflicting duplicate rows")
        df["county"] = df.county.replace(NAME_MAP)
        total = df[df.county == "Total"].set_index("year")
        df = df[df.county != "Total"]
        missing = gadm - set(df.county)
        extra = set(df.county) - gadm
        if missing or extra:
            raise ValueError(f"{ed}: county names do not match GADM: missing {missing}, extra {extra}")
        for y, g in df.groupby("year"):
            checks.append(dict(edition=ed, year=y, n_counties=len(g), sum_counties_ha=g.area_ha.sum(),
                               total_row_ha=total.area_ha.get(y, np.nan),
                               headline_ha=cfg["headline"].get(y, np.nan),
                               sum_counties_t=g.production_t.sum(), total_row_t=total.production_t.get(y, np.nan),
                               duplicate_rows_dropped=n_before - len(df) - len(total)))
        frames.append(df.assign(edition=ed))
    knbs = pd.concat(frames, ignore_index=True)
    checks = pd.DataFrame(checks)
    checks["diff_sum_vs_total_ha"] = checks.sum_counties_ha - checks.total_row_ha
    checks["diff_sum_vs_headline_ha"] = checks.sum_counties_ha - checks.headline_ha
    return knbs, checks


def revisions(knbs):
    a = knbs[knbs.edition == "NAPR2025"].set_index(["county", "year"]).area_ha
    b = knbs[knbs.edition == "NAPR2024"].set_index(["county", "year"]).area_ha
    both = pd.concat({"NAPR2025": a, "NAPR2024": b}, axis=1).dropna().reset_index()
    both["diff_ha"] = both.NAPR2025 - both.NAPR2024
    both["diff_pct"] = 100 * both.diff_ha / both.NAPR2024.replace(0, np.nan)
    summary = (both.groupby("year")
               .agg(n_counties_revised=("diff_ha", lambda x: int((x != 0).sum())),
                    national_diff_ha=("diff_ha", "sum"),
                    max_abs_county_diff_pct=("diff_pct", lambda x: np.nanmax(np.abs(x))))
               .reset_index())
    return both, summary


def metrics(x, y, label):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = (x > 0) & (y > 0)
    r = stats.pearsonr(x, y)[0]
    rlog = stats.pearsonr(np.log10(x[ok]), np.log10(y[ok]))[0]
    rho = stats.spearmanr(x, y)[0]
    return dict(comparison=label, n_counties=len(x), pearson_r=r, pearson_r_log=rlog, spearman_rho=rho,
                total_worldcereal_ha=y.sum(), total_knbs_ha=x.sum(), ratio_totals=y.sum() / x.sum(),
                median_county_ratio=np.median(y[ok] / x[ok]))


def main():
    for d in (PROCESSED / "knbs", TABLES, MAPS):
        d.mkdir(parents=True, exist_ok=True)
    knbs, checks = load_knbs()
    knbs.to_csv(PROCESSED / "knbs/knbs_maize_county.csv", index=False)
    checks.to_csv(TABLES / "08_knbs_parse_checks.csv", index=False)
    rev, rev_sum = revisions(knbs)
    rev.to_csv(TABLES / "08_knbs_revisions.csv", index=False)

    wc = pd.read_csv(TABLES / "06_outcome_by_county.csv")
    wc["maize_seasons_sum_ha"] = wc.maize_main_ha + wc.maize_second_ha
    k = knbs[(knbs.edition == PRIMARY) & (knbs.year == YEAR)][["county", "area_ha", "production_t"]]
    k = k.rename(columns={"area_ha": "knbs_area_ha", "production_t": "knbs_production_t"})
    k_other = (knbs[(knbs.edition == "NAPR2024") & (knbs.year == YEAR)]
               .set_index("county").area_ha.rename("knbs_area_ha_NAPR2024"))
    k_mean = (knbs[(knbs.edition == PRIMARY) & knbs.year.between(2020, 2022)]
              .groupby("county").area_ha.mean().rename("knbs_area_ha_mean2020_22"))
    v = (k.merge(wc[["county", "crop_ha", "maize_ha", "maize_main_ha", "maize_second_ha", "maize_seasons_sum_ha"]],
                 on="county", how="left")
         .join(k_other, on="county").join(k_mean, on="county").fillna({"maize_ha": 0, "maize_seasons_sum_ha": 0}))
    v["ratio_either"] = v.maize_ha / v.knbs_area_ha.replace(0, np.nan)
    v["ratio_seasons_sum"] = v.maize_seasons_sum_ha / v.knbs_area_ha.replace(0, np.nan)
    v = v.sort_values("knbs_area_ha", ascending=False)
    v.to_csv(TABLES / "08_validation_county_2021.csv", index=False)

    m = pd.DataFrame([
        metrics(v.knbs_area_ha, v.maize_ha, "WC either-season vs KNBS 2021"),
        metrics(v.knbs_area_ha, v.maize_seasons_sum_ha, "WC main+second vs KNBS 2021"),
        metrics(v.knbs_area_ha_NAPR2024, v.maize_ha, "WC either-season vs KNBS 2021 (2024 edition)"),
        metrics(v.knbs_area_ha_mean2020_22, v.maize_ha, "WC either-season vs KNBS mean 2020-22"),
    ])
    m.to_csv(TABLES / "08_validation_metrics.csv", index=False)

    plot_scatter(v, m)
    plot_ratio_map(v)
    report(checks, rev_sum, m, v)
    print(md_table(m, ".3f"))
    print("\nDone. See outputs/08_validation_summary.md")


def plot_scatter(v, m):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)
    for ax, col, lab, row in [(axes[0], "maize_ha", "either season (physical area)", 0),
                              (axes[1], "maize_seasons_sum_ha", "main + second season", 1)]:
        x, y = v.knbs_area_ha, v[col].clip(lower=10)
        ax.scatter(x, y, s=22, color="#2f6f3e", alpha=0.8)
        lim = [10, max(x.max(), y.max()) * 1.5]
        ax.plot(lim, lim, "k--", lw=0.8, label="1:1")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        r = np.log10(y / x)
        for _, rr in v.assign(r=r).loc[lambda d: (d.r.abs() > 0.5) | (d.knbs_area_ha > 100_000)].iterrows():
            ax.annotate(rr.county, (rr.knbs_area_ha, max(rr[col], 10)), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
        mm = m.iloc[row]
        ax.set_title(f"WorldCereal {lab}\nSpearman rho = {mm.spearman_rho:.2f}, "
                     f"log r = {mm.pearson_r_log:.2f}, total ratio = {mm.ratio_totals:.2f}", fontsize=10)
        ax.set_xlabel(f"KNBS maize area {YEAR} (ha, NAPR 2025)")
        ax.set_ylabel("WorldCereal 2021 maize area (ha)")
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("County maize area: WorldCereal vs KNBS (47 counties, log scales)")
    fig.savefig(MAPS / "08_validation_scatter.png", dpi=140)
    plt.close(fig)


def plot_ratio_map(v):
    counties = gpd.read_file(COUNTY_FILE).rename(columns={"NAME_1": "county"}).merge(v, on="county")
    counties["log2_ratio"] = np.log2(counties.ratio_either.clip(1 / 16, 16))
    fig, ax = plt.subplots(figsize=(7, 8), constrained_layout=True)
    counties.plot(column="log2_ratio", cmap="RdBu", vmin=-3, vmax=3, ax=ax, edgecolor="grey", linewidth=0.3,
                  legend=True, legend_kwds=dict(label="log2(WorldCereal / KNBS)   -1 = half, +1 = double",
                                                shrink=0.6))
    ax.set_title(f"WorldCereal either-season maize area relative to KNBS {YEAR}")
    ax.set_axis_off()
    fig.savefig(MAPS / "08_validation_ratio_map.png", dpi=140)
    plt.close(fig)


def report(checks, rev_sum, m, v):
    top = v[["county", "knbs_area_ha", "maize_ha", "maize_seasons_sum_ha", "ratio_either", "ratio_seasons_sum"]]
    under = top[top.knbs_area_ha > 20_000].nsmallest(8, "ratio_either")
    over = top[top.knbs_area_ha > 5_000].nlargest(5, "ratio_either")
    lines = ["# 08 - WorldCereal vs KNBS county maize area", "",
             "Generated by `analysis/08_validate_counties.py`.", "",
             "KNBS = reported administrative data (NAPR Annex 1), most likely harvested area summed over "
             "both seasons; WorldCereal = satellite classification of physical area. They measure different "
             "things, so the county pattern (correlation) matters more than matching totals.", "",
             "## Parsing checks", "", md_table(checks.drop(columns=["sum_counties_t", "total_row_t"]), ",.0f"), "",
             "## KNBS revisions between editions (same year)", "", md_table(rev_sum, ",.2f"), "",
             "## Agreement metrics", "", md_table(m, ".3f"), "",
             "## Largest under-estimates by WorldCereal (counties with > 20,000 ha in KNBS)", "",
             md_table(under, ",.2f"), "",
             "## Largest over-estimates (counties with > 5,000 ha in KNBS)", "", md_table(over, ",.2f"), "",
             "![scatter](maps/08_validation_scatter.png)", "", "![ratio map](maps/08_validation_ratio_map.png)", ""]
    (OUTPUTS / "08_validation_summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

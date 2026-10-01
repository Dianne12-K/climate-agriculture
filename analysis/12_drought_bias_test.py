"""
12 - Drought-bias test: did the 2021 snapshot distort the maize outcome?

Why: the outcome (WorldCereal) is a single year. KNBS shows 2021 was a normal
year nationally, but maize area in dry counties (Kajiado, Wajir, Turkana,
Isiolo, Marsabit, ...) was 18-50% of their 2019-2024 average - consistent with
the 2020-2021 drought. A model trained on a drought year could learn that dry
areas are less suitable than they are in an average year.

Data: CHIRPS v3.0 monthly rainfall, Africa, 0.05 deg (Funk et al.; CHC UCSB),
      clipped to Kenya directly from https://data.chc.ucsb.edu/products/CHIRPS/v3.0/
      -> data/chirps_v3/ (raw, ~30 MB).

The maize seasons behind the 2021 WorldCereal map cover the short rains
Oct-Dec 2020 and the long rains Mar-May 2021. For each cell:
    rain_2021      = OND 2020 + MAM 2021
    normal         = mean of OND + MAM over 1991-2020 (WMO normal)
    anomaly_ratio  = rain_2021 / normal          (1 = normal, 0.7 = 30% below)
    percentile     = rank of rain_2021 among the 29 seasonal pairs OND(y-1)+MAM(y), 1992-2020

Tests (spatial CV, same folds as script 09, model = RF and XGB on the projection
set P2: climate normals + soil + terrain; NDVI left out because 2021 greenness
would itself carry the drought):
  1. Are out-of-fold residuals (observed - predicted maize share) related to the
     2021 anomaly? A positive correlation = drier-than-normal cells have less maize
     than the climate normals predict = drought imprint in the outcome.
  2. Does adding the 2021 anomaly as a predictor improve skill (paired folds)?
  3. Drought-corrected baseline: model WITH the anomaly, predicted once with the
     real 2021 anomaly and once with anomaly = 1 (a normal year). The difference
     = how much the 2021 drought lowers the suitability map, by county.
  4. Cross-check: county mean 2021 anomaly vs the KNBS ratio 2021 / mean of other years.

Outputs: outputs/tables/12_*.csv, outputs/maps/12_*.png, outputs/12_drought_bias_test.md
"""
import importlib
import time
from concurrent.futures import ThreadPoolExecutor

import common  # noqa: F401  (sets PROJ/GDAL paths; must be first)
from common import DATA, KENYA_FILE, MAPS, OUTPUTS, PROCESSED, TABLES, TEMPLATE, md_table
from modeling import make_model

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import rasterio.plot
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds
from scipy import stats

mc = importlib.import_module("09_model_comparison")  # same folds and scoring as script 09
CHIRPS_URL = "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/monthly/africa/tifs/chirps-v3.0.{y}.{m:02d}.tif"
RAW = DATA / "chirps_v3"
BBOX = (33.5, -5.1, 42.3, 5.4)
NORMAL = range(1991, 2021)
OND, MAM = (10, 11, 12), (3, 4, 5)
ALGOS = ["RF", "XGB"]


# ------------------------------------------------------------------ download
def fetch(y, m):
    out = RAW / f"chirps-v3.0.{y}.{m:02d}_kenya.tif"
    if out.exists():
        return out
    url = CHIRPS_URL.format(y=y, m=m)
    for attempt in range(3):
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4"), \
                    rasterio.open("/vsicurl/" + url) as s:
                win = from_bounds(*BBOX, s.transform).round_offsets().round_lengths()
                a = s.read(1, window=win)
                prof = dict(driver="GTiff", width=a.shape[1], height=a.shape[0], count=1, dtype=a.dtype,
                            crs=s.crs, transform=s.window_transform(win), nodata=-9999.0, compress="deflate")
            tmp = out.with_suffix(".part.tif")
            with rasterio.open(tmp, "w", **prof) as d:
                d.write(a, 1)
                d.update_tags(source_url=url)
            tmp.replace(out)
            return out
        except Exception:
            if attempt == 2:
                raise
            time.sleep(10)


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = [(y, m) for y in NORMAL for m in OND + MAM] + [(2021, m) for m in MAM]
    with ThreadPoolExecutor(6) as pool:
        files = list(pool.map(lambda ym: fetch(*ym), jobs))
    print(f"CHIRPS: {len(files)} monthly Kenya clips in {RAW}")


def read_month(y, m):
    with rasterio.open(RAW / f"chirps-v3.0.{y}.{m:02d}_kenya.tif") as s:
        a = s.read(1).astype("float64")
        return np.where(a < 0, np.nan, a), s.transform, s.crs


# ------------------------------------------------------------------ anomaly
def anomaly_grids():
    ond = {y: sum(read_month(y, m)[0] for m in OND) for y in NORMAL}
    mam = {y: sum(read_month(y, m)[0] for m in MAM) for y in list(NORMAL) + [2021]}
    _, tr, crs = read_month(2021, 3)
    rain21 = ond[2020] + mam[2021]
    normal = np.mean([ond[y] for y in NORMAL], 0) + np.mean([mam[y] for y in NORMAL], 0)
    pairs = np.stack([ond[y - 1] + mam[y] for y in range(1992, 2021)])
    pct = 100 * (pairs < rain21).mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = rain21 / normal
        ond_ratio = ond[2020] / np.mean([ond[y] for y in NORMAL], 0)
        mam_ratio = mam[2021] / np.mean([mam[y] for y in NORMAL], 0)
    return dict(anomaly_ratio=ratio, percentile=pct, ond2020_ratio=ond_ratio, mam2021_ratio=mam_ratio), tr, crs


def to_template(grids, tr, crs):
    with rasterio.open(TEMPLATE) as t:
        tt, shape, tcrs = t.transform, (t.height, t.width), t.crs
    out = {}
    for k, a in grids.items():
        dst = np.full(shape, np.nan, dtype="float32")
        reproject(a.astype("float32"), dst, src_transform=tr, src_crs=crs, src_nodata=np.nan,
                  dst_transform=tt, dst_crs=tcrs, dst_nodata=np.nan, resampling=Resampling.bilinear)
        out[k] = dst
    return out, tt, shape


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    for d in (TABLES, MAPS):
        d.mkdir(parents=True, exist_ok=True)
    download()
    grids, tr, crs = anomaly_grids()
    tgrid, tt, shape = to_template(grids, tr, crs)

    df = pd.read_csv(PROCESSED / "model/model_table.csv.gz")
    for k, g in tgrid.items():
        df[k] = g[df.row.to_numpy(), df.col.to_numpy()]
    train_all = df[~df.excluded_county].reset_index(drop=True)      # same rows/order as script 09
    folds = mc.spatial_folds(train_all)
    ok = train_all.anomaly_ratio.notna().to_numpy()
    tr_df, folds = train_all[ok].reset_index(drop=True), folds[ok]
    print(f"training cells with CHIRPS: {len(tr_df):,} of {len(train_all):,}")

    sel = pd.read_csv(TABLES / "09_selected_predictors.csv")
    p2 = sel[sel.kept & sel.group.isin(["climate", "soil", "terrain"])].variable.tolist()
    y = tr_df.maize_share.to_numpy()

    rows, oof = [], {}
    for algo in ALGOS:
        for variant, vars_ in [("P2", p2), ("P2+anomaly2021", p2 + ["anomaly_ratio"])]:
            X = tr_df[vars_].to_numpy("float64")
            p_all = np.empty(len(y))
            for k in range(mc.N_FOLDS):
                tr_i, te = folds != k, folds == k
                p = np.clip(make_model(algo).fit(X[tr_i], y[tr_i]).predict(X[te]), 0, 1)
                p_all[te] = p
                rows.append(dict(model=algo, variant=variant, fold=k, **mc.scores(y[te], p)))
            oof[(algo, variant)] = p_all
            print(f"  {algo} {variant:16s} R2 {np.mean([r['r2'] for r in rows[-mc.N_FOLDS:]]):.3f}", flush=True)
    cv = pd.DataFrame(rows)
    cv.to_csv(TABLES / "12_cv_with_anomaly.csv", index=False)
    piv = cv.pivot_table(index=["model", "fold"], columns="variant", values="r2")
    gain = (piv["P2+anomaly2021"] - piv["P2"]).groupby("model").agg(["mean", "min", "max", lambda x: int((x > 0).sum())])
    gain.columns = ["r2_gain_mean", "r2_gain_min", "r2_gain_max", "folds_improved"]
    gain = gain.reset_index()

    # ---- test 1: residuals vs 2021 anomaly
    tr_df["dry_zone"] = pd.qcut(tr_df.pr_mam + tr_df.pr_ond, 3, labels=["driest third", "middle", "wettest third"])
    res_rows = []
    for algo in ALGOS:
        resid = y - oof[(algo, "P2")]
        tr_df[f"resid_{algo}"] = resid
        res_rows.append(dict(model=algo, zone="all", n=len(y),
                             spearman_resid_vs_anomaly=stats.spearmanr(resid, tr_df.anomaly_ratio)[0],
                             spearman_resid_vs_percentile=stats.spearmanr(resid, tr_df.percentile)[0]))
        for z, g in tr_df.groupby("dry_zone", observed=True):
            res_rows.append(dict(model=algo, zone=str(z), n=len(g),
                                 spearman_resid_vs_anomaly=stats.spearmanr(g[f"resid_{algo}"], g.anomaly_ratio)[0],
                                 spearman_resid_vs_percentile=stats.spearmanr(g[f"resid_{algo}"], g.percentile)[0]))
    res = pd.DataFrame(res_rows)
    res.to_csv(TABLES / "12_residual_correlations.csv", index=False)
    tr_df["anomaly_bin"] = pd.cut(tr_df.anomaly_ratio, [0, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 10],
                                  labels=["<0.6", "0.6-0.7", "0.7-0.8", "0.8-0.9", "0.9-1.0", "1.0-1.1", "1.1-1.25", ">1.25"])
    binned = (tr_df.groupby("anomaly_bin", observed=True)
              .agg(n_cells=("maize_share", "size"), mean_resid_RF=("resid_RF", "mean"),
                   mean_resid_XGB=("resid_XGB", "mean")).reset_index())
    binned.to_csv(TABLES / "12_residual_by_anomaly.csv", index=False)

    # ---- test 3: drought-corrected baseline on ALL cells (incl. excluded counties)
    full = df[df.anomaly_ratio.notna()].reset_index(drop=True)
    corr_rows = []
    effect = {}
    for algo in ALGOS:
        m = make_model(algo).fit(tr_df[p2 + ["anomaly_ratio"]].to_numpy("float64"), y)
        X = full[p2 + ["anomaly_ratio"]].to_numpy("float64")
        lo, hi = tr_df.anomaly_ratio.min(), tr_df.anomaly_ratio.max()
        X[:, -1] = np.clip(X[:, -1], lo, hi)
        p_actual = np.clip(m.predict(X), 0, 1)
        Xn = X.copy()
        Xn[:, -1] = np.clip(1.0, lo, hi)
        p_normal = np.clip(m.predict(Xn), 0, 1)
        effect[algo] = p_normal - p_actual                       # > 0: drought lowered the map here
    full["drought_effect"] = np.mean([effect[a] for a in ALGOS], 0)
    w = full.n_crop.to_numpy("float64")
    by_cty = (full.assign(w=w, we=w * full.drought_effect, wa=w * full.anomaly_ratio)
              .groupby("county").agg(cells=("w", "size"), wsum=("w", "sum"), we=("we", "sum"), wa=("wa", "sum")))
    by_cty["mean_anomaly_2021"] = by_cty.wa / by_cty.wsum
    by_cty["drought_effect_on_share"] = by_cty.we / by_cty.wsum
    by_cty = by_cty[["cells", "mean_anomaly_2021", "drought_effect_on_share"]].reset_index()

    # ---- test 4: KNBS cross-check
    k = pd.read_csv(PROCESSED / "knbs/knbs_maize_county.csv")
    k = pd.concat([k[k.edition == "NAPR2025"], k[(k.edition == "NAPR2024") & (k.year == 2019)]])
    p = k.pivot_table(index="county", columns="year", values="area_ha")
    knbs_ratio = (p[2021] / p.drop(columns=2021).mean(axis=1)).rename("knbs_2021_vs_other_years")
    by_cty = by_cty.join(knbs_ratio, on="county")
    by_cty.sort_values("drought_effect_on_share", ascending=False).to_csv(TABLES / "12_drought_effect_by_county.csv", index=False)
    rho_knbs = stats.spearmanr(by_cty.mean_anomaly_2021, by_cty.knbs_2021_vs_other_years, nan_policy="omit")[0]

    nat = dict(cropland_weighted_drought_effect=float(np.average(full.drought_effect, weights=w)),
               pct_cells_effect_gt_0_05=float(100 * (full.drought_effect > 0.05).mean()),
               cropland_weighted_anomaly=float(np.average(full.anomaly_ratio, weights=w)),
               pct_cropland_cells_below_80pct=float(100 * np.average(full.anomaly_ratio < 0.8, weights=w)))
    plots(tgrid, tt, shape, binned, full)
    report(nat, gain, res, binned, by_cty, rho_knbs, len(tr_df), time.time() - t0)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. See outputs/12_drought_bias_test.md")


def plots(tgrid, tt, shape, binned, full):
    ext = rasterio.plot.plotting_extent(np.empty(shape), tt)
    kenya = gpd.read_file(KENYA_FILE)
    with rasterio.open(TEMPLATE) as t:
        pass
    eff = np.full(shape, np.nan, dtype="float32")
    eff[full.row.to_numpy(), full.col.to_numpy()] = full.drought_effect.to_numpy()
    from common import kenya_mask_on
    km = kenya_mask_on(tt, shape)
    fig, axes = plt.subplots(1, 3, figsize=(17, 6), constrained_layout=True)
    im = axes[0].imshow(np.where(km, tgrid["anomaly_ratio"], np.nan), extent=ext, cmap="BrBG", vmin=0.4, vmax=1.6)
    axes[0].set_title("Rainfall Oct-Dec 2020 + Mar-May 2021\nrelative to 1991-2020 normal (CHIRPS v3)")
    fig.colorbar(im, ax=axes[0], shrink=0.7, label="ratio to normal (1 = normal)")
    x = np.arange(len(binned))
    axes[1].bar(x - 0.2, binned.mean_resid_RF, 0.4, label="RF", color="#3182bd")
    axes[1].bar(x + 0.2, binned.mean_resid_XGB, 0.4, label="XGB", color="#e6550d")
    axes[1].axhline(0, color="grey", lw=0.8)
    axes[1].set_xticks(x, binned.anomaly_bin, rotation=45)
    axes[1].set_xlabel("2021 rainfall relative to normal")
    axes[1].set_ylabel("mean residual (observed - predicted maize share)")
    axes[1].set_title("Model errors vs 2021 rainfall anomaly\n(spatial CV, no anomaly in model)")
    axes[1].legend()
    im2 = axes[2].imshow(eff, extent=ext, cmap="PuOr_r", vmin=-0.1, vmax=0.1)
    axes[2].set_title("Drought effect on the suitability map\n(normal-year minus 2021 prediction)")
    fig.colorbar(im2, ax=axes[2], shrink=0.7, label="change in maize share")
    for ax in (axes[0], axes[2]):
        kenya.boundary.plot(ax=ax, color="black", linewidth=0.6)
        ax.set_xlim(33.8, 42.0)
        ax.set_ylim(-4.8, 5.1)
    fig.savefig(MAPS / "12_drought_bias.png", dpi=130)
    plt.close(fig)


def report(nat, gain, res, binned, by_cty, rho_knbs, n, secs):
    top = by_cty.sort_values("drought_effect_on_share", ascending=False)
    lines = ["# 12 - Drought-bias test (single-year outcome)", "",
             "Generated by `analysis/12_drought_bias_test.py`. Rainfall: CHIRPS v3.0 monthly, 1991-2021.", "",
             f"Training cells with rainfall data: {n:,}.", "",
             "## How dry were the 2021 maize seasons on cropland?", "",
             f"- Cropland-weighted rainfall Oct-Dec 2020 + Mar-May 2021: **{nat['cropland_weighted_anomaly']:.2f} x normal**; "
             f"{nat['pct_cropland_cells_below_80pct']:.0f}% of cropland cells received < 80% of normal.",
             f"- Cross-check: county mean anomaly vs KNBS 2021 / other-years ratio, Spearman rho = **{rho_knbs:.2f}**.", "",
             "## Test 1 - are model errors related to the 2021 anomaly?", "",
             "Positive = drier-than-normal cells have less maize than climate normals predict (drought imprint).", "",
             md_table(res, ".3f"), "", md_table(binned, ".3f"), "",
             "## Test 2 - does knowing the 2021 anomaly improve the model? (paired spatial folds)", "",
             md_table(gain, ".3f"), "",
             "## Test 3 - how much does the drought lower the suitability map?", "",
             f"- Cropland-weighted effect (normal-year minus 2021 prediction, RF/XGB mean): "
             f"**{nat['cropland_weighted_drought_effect']:+.3f}** maize share; "
             f"{nat['pct_cells_effect_gt_0_05']:.1f}% of cells change by more than +0.05.", "",
             "Counties most affected:", "", md_table(top.head(10), ".3f"), "",
             "![drought](maps/12_drought_bias.png)", "", f"Runtime: {secs / 60:.1f} min."]
    (OUTPUTS / "12_drought_bias_test.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

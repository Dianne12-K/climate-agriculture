"""
10 - Project maize suitability to 2041-2070 and quantify where the uncertainty comes from.

Why NDVI is left out here: satellite vegetation has no future projection, and
holding it at today's values would be wrong (vegetation responds to climate).
Projections therefore use two predictor sets whose inputs exist in the future:
    P1_climate          climate variables selected in script 09 (set S1)
    P2_climate+soil+terrain   S1 + selected soil + selected terrain variables
Soil and terrain are held constant (they do not change on this time scale).

Ensemble per SSP: 2 predictor sets x 4 algorithms x 5 GCMs = 40 members.

Steps
  1. Fit the 4 algorithms x 2 sets on all training cells (low-detection counties
     excluded, as in script 09).
  2. Clamp predictors to the training range before predicting (as Maxent does),
     so no model extrapolates response curves beyond the data.
  3. Predict for every observation cell (>= 5% cropland, ALL counties) under the
     baseline and each of the 15 GCM x SSP scenarios.
  4. Change = future - baseline for the same set/algorithm. Summaries: ensemble
     median change, agreement on the sign of change, % cells gaining/losing > 0.1.
  5. Uncertainty decomposition (per SSP, balanced 2 x 4 x 5 design): share of the
     variance in projected change due to GCM, algorithm, predictor set and their
     interactions (two-way ANOVA-style main effects; remainder = interactions).
  6. MESS (Elith et al. 2010): where future climate is outside the training range
     (MESS < 0 = novel climate, projections are extrapolation there).
  7. County check: predicted maize area (predicted share x cropland) vs KNBS 2021,
     including the 10 counties excluded from training.

Outputs: processed/projections/*.tif and predictions_*.npz
         outputs/tables/10_*.csv, outputs/maps/10_*.png, outputs/10_future_projections.md
"""
import time

import common  # noqa: F401  (sets PROJ/GDAL paths; must be first)
from common import COUNTY_FILE, KENYA_FILE, MAPS, OUTPUTS, PROCESSED, TABLES, TEMPLATE, md_table
from modeling import MODELS, make_model

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import rasterio.plot
from scipy import stats

PRED = PROCESSED / "predictors"
OUT = PROCESSED / "projections"
GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]
SSPS = ["ssp126", "ssp370", "ssp585"]
SSP_LABEL = {"ssp126": "SSP1-2.6", "ssp370": "SSP3-7.0", "ssp585": "SSP5-8.5"}
CHANGE_T = 0.1  # "gain"/"loss" = change in maize share larger than this


# ------------------------------------------------------------------ inputs
def projection_sets():
    sel = pd.read_csv(TABLES / "09_selected_predictors.csv")
    kept = sel[sel.kept]
    clim = kept[kept.group == "climate"].variable.tolist()
    static = kept[kept.group.isin(["soil", "terrain"])].variable.tolist()
    return {"P1_climate": clim, "P2_climate+soil+terrain": clim + static}, clim, static


def read_bands(path, names, rows, cols):
    with rasterio.open(path) as s:
        desc = list(s.descriptions)
        return {n: s.read(desc.index(n) + 1)[rows, cols] for n in names}


def load_cells(clim, static):
    df = pd.read_csv(PROCESSED / "model/model_table.csv.gz")  # built by script 09, complete predictors
    r, c = df.row.to_numpy(), df.col.to_numpy()
    scen = {"baseline": {v: df[v].to_numpy() for v in clim}}
    for g in GCMS:
        for s in SSPS:
            scen[f"{g}_{s}"] = read_bands(PRED / f"climate_{g}_{s}.tif", clim, r, c)
    return df, scen


def matrix(df, scen_vals, vars_, clim):
    return np.column_stack([scen_vals[v] if v in clim else df[v].to_numpy() for v in vars_]).astype("float64")


# ------------------------------------------------------------------ MESS
def mess(train, new):
    """Multivariate environmental similarity surface (Elith et al. 2010).
    train: (n, p) training predictors, new: (m, p). Returns MESS (m,) and index of
    the most dissimilar variable (m,)."""
    sims = np.empty(new.shape)
    for j in range(train.shape[1]):
        t = np.sort(train[:, j])
        lo, hi = t[0], t[-1]
        rng = hi - lo if hi > lo else 1.0
        p = new[:, j]
        f = 100.0 * np.searchsorted(t, p, side="left") / len(t)
        s = np.where(f <= 50, 2 * f, 2 * (100 - f))
        s = np.where(p < lo, 100 * (p - lo) / rng, s)
        s = np.where(p > hi, 100 * (hi - p) / rng, s)
        sims[:, j] = s
    return sims.min(1), sims.argmin(1)


# ------------------------------------------------------------------ uncertainty
def decompose(D):
    """D: (sets, algos, gcms, cells) change values. Returns sums of squares
    (summed over cells) for each main effect and the interactions."""
    grand = D.mean((0, 1, 2), keepdims=True)
    n_s, n_a, n_g = D.shape[:3]
    ss = {}
    ss["predictor set"] = (n_a * n_g * ((D.mean((1, 2), keepdims=True) - grand) ** 2)).sum()
    ss["algorithm"] = (n_s * n_g * ((D.mean((0, 2), keepdims=True) - grand) ** 2)).sum()
    ss["GCM"] = (n_s * n_a * ((D.mean((0, 1), keepdims=True) - grand) ** 2)).sum()
    total = ((D - grand) ** 2).sum()
    ss["interactions"] = total - sum(ss.values())
    return ss, total


def dominant_source(D):
    grand = D.mean((0, 1, 2))
    n_s, n_a, n_g = D.shape[:3]
    parts = np.stack([n_a * n_g * ((D.mean((1, 2)) - grand) ** 2).sum(0),
                      n_s * n_g * ((D.mean((0, 2)) - grand) ** 2).sum(0),
                      n_s * n_a * ((D.mean((0, 1)) - grand) ** 2).sum(0)])
    return parts.argmax(0)  # 0 set, 1 algorithm, 2 GCM


# ------------------------------------------------------------------ rasters
def to_grid(values, rows, cols, shape):
    g = np.full(shape, np.nan, dtype="float32")
    g[rows, cols] = values
    return g


def write_tif(path, layers, names, tt, crs):
    h, w = layers[0].shape
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=len(layers), dtype="float32",
                       crs=crs, transform=tt, nodata=np.nan, compress="deflate", predictor=3) as dst:
        for i, (a, n) in enumerate(zip(layers, names), 1):
            dst.write(a.astype("float32"), i)
            dst.set_band_description(i, n)
        dst.update_tags(script="analysis/10_future_projections.py")


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    for d in (OUT, TABLES, MAPS):
        d.mkdir(parents=True, exist_ok=True)
    with rasterio.open(TEMPLATE) as t:
        tt, shape, crs = t.transform, (t.height, t.width), t.crs

    sets, clim, static = projection_sets()
    df, scen = load_cells(clim, static)
    train = ~df.excluded_county.to_numpy()
    y = df.maize_share.to_numpy()
    scen_names = ["baseline"] + [f"{g}_{s}" for g in GCMS for s in SSPS]
    print(f"cells {len(df):,} (training {train.sum():,}); sets: "
          + "; ".join(f"{k} {len(v)} vars" for k, v in sets.items()))

    # ---- 1-3. fit and predict (clamped)
    pred = {}  # (set, algo) -> array (scenarios, cells)
    mess_by_scen = {}
    for set_name, vars_ in sets.items():
        Xb = matrix(df, scen["baseline"], vars_, clim)
        lo, hi = Xb[train].min(0), Xb[train].max(0)
        for algo in MODELS:
            ts = time.time()
            m = make_model(algo).fit(Xb[train], y[train])
            out = np.empty((len(scen_names), len(df)), dtype="float32")
            for i, sc in enumerate(scen_names):
                X = np.clip(matrix(df, scen[sc], vars_, clim), lo, hi)
                out[i] = np.clip(m.predict(X), 0, 1)
            pred[(set_name, algo)] = out
            print(f"  {set_name:24s} {algo:3s} fitted + 16 scenarios predicted ({time.time() - ts:.0f} s)", flush=True)
        if set_name == "P2_climate+soil+terrain":  # MESS on the largest set
            for sc in scen_names[1:]:
                mess_by_scen[sc] = mess(Xb[train], matrix(df, scen[sc], vars_, clim))
            mess_vars = vars_
    np.savez_compressed(OUT / "predictions.npz", scenarios=np.array(scen_names),
                        keys=np.array([f"{s}|{a}" for s, a in pred]),
                        values=np.stack(list(pred.values())), row=df.row.to_numpy(), col=df.col.to_numpy())

    # ---- 4. change summaries
    set_names = list(sets)
    si = {sc: i for i, sc in enumerate(scen_names)}
    base = np.stack([[pred[(s, a)][0] for a in MODELS] for s in set_names])        # (sets, algos, cells)
    w = df.n_crop.to_numpy(dtype="float64")                                         # cropland weights
    rows, dec_rows, county_rows = [], [], []
    ssp_layers, ssp_names = [], []
    counties = df.county.to_numpy()
    for ssp in SSPS:
        fut = np.stack([[[pred[(s, a)][si[f"{g}_{ssp}"]] for g in GCMS] for a in MODELS] for s in set_names])
        D = fut - base[:, :, None, :]                                               # (sets, algos, gcms, cells)
        for i_s, s in enumerate(set_names):
            for i_a, a in enumerate(MODELS):
                for i_g, g in enumerate(GCMS):
                    d = D[i_s, i_a, i_g]
                    rows.append(dict(ssp=SSP_LABEL[ssp], set=s, model=a, gcm=g,
                                     mean_change=d.mean(), cropland_weighted_change=np.average(d, weights=w),
                                     pct_cells_gain=100 * (d > CHANGE_T).mean(),
                                     pct_cells_loss=100 * (d < -CHANGE_T).mean()))
        med = np.median(D.reshape(-1, D.shape[-1]), axis=0)
        agree = (np.sign(D.reshape(-1, D.shape[-1])) == np.sign(med)).mean(0)
        ss, total = decompose(D)
        dec_rows += [dict(ssp=SSP_LABEL[ssp], source=k, share_of_variance=v / total) for k, v in ss.items()]
        dom = dominant_source(D)
        m_ssp, _ = zip(*[mess_by_scen[f"{g}_{ssp}"] for g in GCMS])
        novel_frac = np.mean([m < 0 for m in m_ssp], axis=0)                          # share of GCMs novel
        for cty in np.unique(counties):
            k = counties == cty
            county_rows.append(dict(ssp=SSP_LABEL[ssp], county=cty, excluded_from_training=bool(df.excluded_county[k].iloc[0]),
                                    median_change=np.average(med[k], weights=w[k]),
                                    pct_members_agree=100 * np.average(agree[k], weights=w[k]),
                                    pct_cells_novel_any_gcm=100 * (novel_frac[k] > 0).mean()))
        ssp_layers += [to_grid(med, df.row, df.col, shape), to_grid(agree, df.row, df.col, shape),
                       to_grid(novel_frac, df.row, df.col, shape), to_grid(dom.astype("float32"), df.row, df.col, shape)]
        ssp_names += [f"{ssp}_median_change", f"{ssp}_sign_agreement", f"{ssp}_frac_gcms_novel",
                      f"{ssp}_dominant_uncertainty(0=set,1=algorithm,2=GCM)"]
        print(f"  {SSP_LABEL[ssp]}: median change {np.average(med, weights=w):+.3f}, "
              f"GCM share of variance {ss['GCM'] / total:.0%}", flush=True)

    base_ens = np.median(base.reshape(-1, base.shape[-1]), axis=0)
    write_tif(OUT / "suitability_baseline_ensemble.tif",
              [to_grid(base_ens, df.row, df.col, shape), to_grid(y, df.row, df.col, shape)],
              ["baseline_ensemble_median", "observed_worldcereal_share"], tt, crs)
    write_tif(OUT / "change_2041_2070.tif", ssp_layers, ssp_names, tt, crs)

    change = pd.DataFrame(rows)
    change.to_csv(TABLES / "10_change_by_member.csv", index=False)
    dec = pd.DataFrame(dec_rows)
    dec.to_csv(TABLES / "10_uncertainty_decomposition.csv", index=False)
    cty = pd.DataFrame(county_rows)
    cty.to_csv(TABLES / "10_change_by_county.csv", index=False)

    # MESS summary + most dissimilar variable
    mess_rows = []
    for sc, (mv, arg) in mess_by_scen.items():
        g, s = sc.rsplit("_", 1)
        top = pd.Series(np.array(mess_vars)[arg[mv < 0]]).value_counts()
        mess_rows.append(dict(ssp=SSP_LABEL[s], gcm=g, pct_cells_novel=100 * (mv < 0).mean(),
                              most_dissimilar_variable=top.index[0] if len(top) else ""))
    mess_df = pd.DataFrame(mess_rows)
    mess_df.to_csv(TABLES / "10_mess_summary.csv", index=False)

    # ---- 7. county check vs KNBS (baseline)
    knbs = pd.read_csv(TABLES / "08_validation_county_2021.csv")[["county", "knbs_area_ha", "maize_ha"]]
    # hectares per 10 m WorldCereal pixel (1/12000 degree; <0.4% latitude error in Kenya)
    ha_per_px = (111_320 / 12000) * (110_574 / 12000) / 1e4
    pa = (pd.DataFrame(dict(county=counties, a=base_ens * df.n_crop.to_numpy() * ha_per_px,
                            excl=df.excluded_county.to_numpy()))
          .groupby("county").agg(predicted_maize_ha=("a", "sum"), excluded=("excl", "first")).reset_index())
    kc = knbs.merge(pa, on="county", how="left").fillna({"predicted_maize_ha": 0})
    kc.to_csv(TABLES / "10_county_check_knbs.csv", index=False)
    rho_pred = stats.spearmanr(kc.knbs_area_ha, kc.predicted_maize_ha)[0]
    rho_wc = stats.spearmanr(kc.knbs_area_ha, kc.maize_ha)[0]
    ex = kc[kc.excluded == True]  # noqa: E712
    ratio_ex_pred = (ex.predicted_maize_ha / ex.knbs_area_ha).median()
    ratio_ex_wc = (ex.maize_ha / ex.knbs_area_ha).median()

    plots(df, shape, tt, base_ens, ssp_layers, dec, change, mess_df)
    report(sets, change, dec, cty, mess_df, rho_pred, rho_wc, ratio_ex_pred, ratio_ex_wc, time.time() - t0)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. See outputs/10_future_projections.md")


# ------------------------------------------------------------------ plots
def plots(df, shape, tt, base_ens, ssp_layers, dec, change, mess_df):
    ext = rasterio.plot.plotting_extent(np.empty(shape), tt)
    kenya = gpd.read_file(KENYA_FILE)
    counties = gpd.read_file(COUNTY_FILE)

    def frame(ax, title):
        counties.boundary.plot(ax=ax, color="grey", linewidth=0.2)
        kenya.boundary.plot(ax=ax, color="black", linewidth=0.6)
        ax.set_xlim(33.8, 42.0)
        ax.set_ylim(-4.8, 5.1)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    # change maps: row 1 median change, row 2 agreement, row 3 novel climate
    fig, axes = plt.subplots(3, 4, figsize=(17, 15), constrained_layout=True)
    im0 = axes[0, 0].imshow(to_grid(base_ens, df.row, df.col, shape), extent=ext, cmap="YlGn", vmin=0, vmax=1)
    frame(axes[0, 0], "Baseline suitability\n(ensemble median maize share)")
    fig.colorbar(im0, ax=axes[0, 0], shrink=0.6)
    axes[1, 0].axis("off")
    axes[2, 0].axis("off")
    for j, ssp in enumerate(SSPS, 1):
        med, agree, novel = ssp_layers[4 * (j - 1)], ssp_layers[4 * (j - 1) + 1], ssp_layers[4 * (j - 1) + 2]
        a = axes[0, j].imshow(med, extent=ext, cmap="BrBG", vmin=-0.3, vmax=0.3)
        frame(axes[0, j], f"{SSP_LABEL[ssp]}: median change")
        b = axes[1, j].imshow(agree, extent=ext, cmap="viridis", vmin=0.5, vmax=1)
        frame(axes[1, j], f"{SSP_LABEL[ssp]}: members agreeing on sign")
        c = axes[2, j].imshow(novel, extent=ext, cmap="Reds", vmin=0, vmax=1)
        frame(axes[2, j], f"{SSP_LABEL[ssp]}: share of GCMs with novel climate")
    fig.colorbar(a, ax=axes[0, 1:], shrink=0.6, label="change in maize share (2041-2070 minus 1981-2010)")
    fig.colorbar(b, ax=axes[1, 1:], shrink=0.6, label="fraction of 40 members")
    fig.colorbar(c, ax=axes[2, 1:], shrink=0.6, label="fraction of 5 GCMs with MESS < 0")
    fig.suptitle("Projected maize suitability change on current cropland, 2041-2070 (40-member ensemble per SSP)")
    fig.savefig(MAPS / "10_projection_maps.png", dpi=110)
    plt.close(fig)

    # uncertainty decomposition + spread by GCM and algorithm
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    piv = dec.pivot(index="ssp", columns="source", values="share_of_variance")[
        ["GCM", "algorithm", "predictor set", "interactions"]]
    piv.plot.bar(stacked=True, ax=axes[0], color=["#3182bd", "#e6550d", "#31a354", "#bdbdbd"], rot=0)
    axes[0].set_ylabel("share of variance in projected change")
    axes[0].set_title("Where does projection uncertainty come from?")
    axes[0].legend(fontsize=8)
    c = change.groupby(["ssp", "gcm", "model"]).cropland_weighted_change.mean().reset_index()
    for i, ssp in enumerate(SSP_LABEL.values()):
        s = c[c.ssp == ssp]
        for k, g in enumerate(GCMS):
            vals = s[s.gcm == g].cropland_weighted_change
            axes[1].scatter(np.full(len(vals), i + (k - 2) * 0.12), vals, s=25,
                            color=plt.cm.tab10(k), label=g if i == 0 else None)
    axes[1].axhline(0, color="grey", lw=0.8)
    axes[1].set_xticks(range(3), list(SSP_LABEL.values()))
    axes[1].set_ylabel("Kenya mean change in maize share\n(cropland-weighted; dots = 4 algorithms)")
    axes[1].set_title("Spread across GCMs (colour) and algorithms (dots)")
    axes[1].legend(fontsize=8)
    fig.savefig(MAPS / "10_uncertainty.png", dpi=130)
    plt.close(fig)


def report(sets, change, dec, cty, mess_df, rho_pred, rho_wc, ratio_ex_pred, ratio_ex_wc, secs):
    ens = (change.groupby("ssp").agg(median_change=("cropland_weighted_change", "median"),
                                     min_member=("cropland_weighted_change", "min"),
                                     max_member=("cropland_weighted_change", "max"),
                                     pct_cells_gain=("pct_cells_gain", "median"),
                                     pct_cells_loss=("pct_cells_loss", "median")).reset_index())
    by_gcm = change.pivot_table(index="gcm", columns="ssp", values="cropland_weighted_change", aggfunc="median").reset_index()
    by_algo = change.pivot_table(index="model", columns="ssp", values="cropland_weighted_change", aggfunc="median").reset_index()
    dec_p = dec.pivot(index="source", columns="ssp", values="share_of_variance").reset_index()
    ms = mess_df.groupby("ssp").agg(pct_cells_novel_min=("pct_cells_novel", "min"),
                                    pct_cells_novel_max=("pct_cells_novel", "max"),
                                    most_dissimilar=("most_dissimilar_variable",
                                                     lambda x: x.value_counts().index[0] if (x != "").any() else "")).reset_index()
    c370 = cty[cty.ssp == "SSP3-7.0"].sort_values("median_change")
    lines = ["# 10 - Future projections 2041-2070", "",
             "Generated by `analysis/10_future_projections.py`.", "",
             "NDVI is not used (no future projection). Sets: "
             + "; ".join(f"**{k}** ({len(v)} vars)" for k, v in sets.items()) + ".",
             "Ensemble per SSP: 2 sets x 4 algorithms x 5 GCMs = 40 members. Predictors clamped to the training range.",
             "", "## Kenya-wide change in maize share on current cropland (cropland-weighted)", "",
             md_table(ens, ".3f"), "",
             "Median over algorithms and sets, by GCM:", "", md_table(by_gcm, ".3f"), "",
             "Median over GCMs and sets, by algorithm:", "", md_table(by_algo, ".3f"), "",
             "## Share of variance in projected change, by source", "", md_table(dec_p, ".2f"), "",
             "## Novel climate (MESS < 0) on current cropland", "", md_table(ms, ".1f"), "",
             "## Counties, SSP3-7.0: largest losses and gains (ensemble median, cropland-weighted)", "",
             md_table(pd.concat([c370.head(8), c370.tail(5)]), ".3f"), "",
             "## Baseline check against KNBS 2021", "",
             "- Predicted area = baseline ensemble share x cropland, cells with >= 5% cropland only.",
             f"- Spearman rho, county predicted maize area vs KNBS: **{rho_pred:.2f}** "
             f"(WorldCereal itself: {rho_wc:.2f}).",
             f"- In the 10 counties excluded from training, median ratio to KNBS: predicted **{ratio_ex_pred:.2f}** "
             f"vs WorldCereal {ratio_ex_wc:.2f}.", "",
             "![maps](maps/10_projection_maps.png)", "", "![uncertainty](maps/10_uncertainty.png)", "",
             f"Runtime: {secs / 60:.1f} min."]
    (OUTPUTS / "10_future_projections.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

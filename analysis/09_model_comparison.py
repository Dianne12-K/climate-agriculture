"""
09 - Predictor collinearity, spatial cross-validation and the model comparison
     (4 nested predictor sets x 4 algorithms), baseline climate only.

Outcome : maize share of cropland per 1 km cell (continuous, 0-1), cells with
          >= 5% cropland (script 06).
Training: counties where WorldCereal detects < 25% of the KNBS maize area are
          EXCLUDED (false-absence zones, script 08). Sensitivity run: all counties.

1. Predictor selection (collinearity)
   Candidate variables are added group by group in the order of the nested sets
   (climate -> soil -> NDVI -> terrain) and, within a group, in a fixed order of
   agronomic interpretability. A candidate is skipped if |Spearman rho| > 0.8
   with any variable already chosen. Result: each set is a superset of the last.
     S1 climate | S2 + soil | S3 + NDVI (satellite) | S4 + terrain
2. Spatial autocorrelation: correlogram of the outcome -> block size for CV.
3. Cross-validation, 5 folds:
     spatial : 0.5 x 0.5 degree blocks (~55 km) assigned to folds at random
     random  : ordinary shuffled K-fold (to show how optimistic it is)
4. Algorithms (all predict a share in 0-1):
     GLM  : logistic regression on linear + squared terms (unimodal responses,
            as in classic niche models), fitted as a fractional (quasi-binomial)
            model by giving each cell a y=1 row with weight = share and a y=0 row
            with weight = 1 - share
     GAM  : same fractional logistic model on cubic spline bases (5 knots per
            variable, L2 penalty) - an additive model without automatic smoothness
            selection (pyGAM/mgcv not used)
     RF   : random forest regression
     XGB  : gradient boosting with objective reg:logistic
5. Metrics on held-out folds: R2, RMSE, MAE, Spearman rho, and AUC for
   presence (share >= 0.3) as the binary sensitivity check.
6. Permutation importance (spatial CV test folds) for RF and XGB, set S4.

Outputs: processed/model/model_table.csv.gz
         outputs/tables/09_*.csv, outputs/maps/09_*.png, outputs/09_model_comparison.md
"""
import sys
import time

import common  # noqa: F401  (sets PROJ/GDAL paths; must be first)
from common import MAPS, OUTPUTS, PROCESSED, TABLES, md_table

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold

from modeling import MODELS, SEED, make_model

N_FOLDS = 5
BLOCK_DEG = 0.5
RHO_MAX = 0.8
PRESENCE = 0.3
PRED = PROCESSED / "predictors"
OUT_MODEL = PROCESSED / "model"

# Counties excluded from training: WorldCereal maize area < 25% of KNBS 2021 (script 08)
EXCLUDED_COUNTIES = ["Nyamira", "Kwale", "Kilifi", "Kisii", "Vihiga", "Murang'a",
                     "Homa Bay", "Bomet", "Lamu", "Mandera"]

# candidate order = priority when two variables are collinear (first one is kept)
CANDIDATES = {
    "climate": ["pr_mam", "pr_ond", "bio1", "tmax_mam", "hot_months_tmax30", "bio12", "bio15",
                "bio2", "bio4", "bio7", "bio14", "bio17", "gsl", "gdd10", "bio5", "bio6",
                "tmax_ond", "bio3", "bio8", "bio9", "bio10", "bio11", "bio13", "bio16",
                "bio18", "bio19", "gsp", "gst", "ngd10"],
    "soil": ["phh2o_0_30", "soc_0_30", "clay_0_30", "sand_0_30", "cec_0_30", "awc_mm",
             "nitrogen_0_30", "bdod_0_30", "cfvo_0_30"],   # silt left out: silt = 100 - sand - clay
    "ndvi": ["ndvi_jf", "ndvi_amplitude", "ndvi_mam", "ndvi_ond", "ndvi_mean"],
    "terrain": ["slope_deg", "elevation_sd", "elevation"],
}
SETS = {"S1_climate": ["climate"], "S2_+soil": ["climate", "soil"],
        "S3_+ndvi": ["climate", "soil", "ndvi"], "S4_+terrain": ["climate", "soil", "ndvi", "terrain"]}
FILES = {"climate": "climate_baseline.tif", "soil": "soil.tif", "ndvi": "ndvi_2012_2021.tif",
         "terrain": "terrain.tif"}


# ------------------------------------------------------------------ data
def build_table():
    obs = pd.read_csv(PROCESSED / "outcome/observations_1km.csv")
    obs = obs[obs.obs_crop05].copy()
    r, c = obs.row.to_numpy(), obs.col.to_numpy()
    for group, fname in FILES.items():
        with rasterio.open(PRED / fname) as s:
            names = list(s.descriptions)
            arr = s.read()
        for i, n in enumerate(names):
            if n in CANDIDATES[group]:
                obs[n] = arr[i, r, c]
    allvars = [v for g in CANDIDATES.values() for v in g]
    n0 = len(obs)
    obs = obs.dropna(subset=allvars)
    obs["excluded_county"] = obs.county.isin(EXCLUDED_COUNTIES)
    obs["block"] = (np.floor(obs.lon / BLOCK_DEG).astype(int).astype(str) + "_" +
                    np.floor(obs.lat / BLOCK_DEG).astype(int).astype(str))
    OUT_MODEL.mkdir(parents=True, exist_ok=True)
    obs.to_csv(OUT_MODEL / "model_table.csv.gz", index=False)
    return obs, n0 - len(obs)


def select_predictors(df):
    rho = df[[v for g in CANDIDATES.values() for v in g]].corr(method="spearman")
    rho.to_csv(TABLES / "09_correlation_matrix.csv")
    chosen, rows = [], []
    for group, cands in CANDIDATES.items():
        for v in cands:
            if chosen:
                mx = rho.loc[v, chosen].abs()
                partner, r = mx.idxmax(), mx.max()
            else:
                partner, r = None, 0.0
            keep = r <= RHO_MAX
            rows.append(dict(group=group, variable=v, kept=keep, max_abs_rho_with_kept=r,
                             most_correlated_kept=partner))
            if keep:
                chosen.append(v)
    sel = pd.DataFrame(rows)
    sel.to_csv(TABLES / "09_selected_predictors.csv", index=False)
    sets = {name: [v for v in chosen if sel.set_index("variable").group[v] in groups]
            for name, groups in SETS.items()}
    return sets, rho, sel


# ------------------------------------------------------------------ spatial structure
def correlogram(df, n=5000, max_km=300, step_km=10):
    rng = np.random.default_rng(SEED)
    d = df.sample(min(n, len(df)), random_state=SEED)
    lat, lon, y = np.radians(d.lat.to_numpy()), np.radians(d.lon.to_numpy()), d.maize_share.to_numpy()
    i, j = np.triu_indices(len(d), 1)
    keep = rng.random(len(i)) < min(1.0, 3e6 / len(i))
    i, j = i[keep], j[keep]
    x = (lon[i] - lon[j]) * np.cos((lat[i] + lat[j]) / 2)
    dist = 6371 * np.hypot(x, lat[i] - lat[j])
    bins = np.arange(0, max_km + step_km, step_km)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (dist >= lo) & (dist < hi)
        if m.sum() > 100:
            out.append(dict(dist_km=(lo + hi) / 2, n_pairs=int(m.sum()), corr=np.corrcoef(y[i[m]], y[j[m]])[0, 1]))
    return pd.DataFrame(out)


def spatial_folds(df):
    rng = np.random.default_rng(SEED)
    blocks = df.block.unique()
    fold_of = dict(zip(blocks, rng.permutation(np.arange(len(blocks)) % N_FOLDS)))
    return df.block.map(fold_of).to_numpy()


def random_folds(df):
    f = np.empty(len(df), dtype=int)
    for k, (_, te) in enumerate(KFold(N_FOLDS, shuffle=True, random_state=SEED).split(df)):
        f[te] = k
    return f


# ------------------------------------------------------------------ models
# model definitions (GLM, GAM, RF, XGB) are shared with script 10: see modeling.py


def scores(y, p):
    p = np.clip(p, 0, 1)
    pres = (y >= PRESENCE).astype(int)
    return dict(r2=r2_score(y, p), rmse=mean_squared_error(y, p) ** 0.5, mae=mean_absolute_error(y, p),
                spearman=stats.spearmanr(y, p)[0],
                auc_presence=roc_auc_score(pres, p) if 0 < pres.mean() < 1 else np.nan)


def run_cv(df, sets, folds, cv_name, training, importance=False):
    rows, imp = [], []
    y = df.maize_share.to_numpy()
    for set_name, vars_ in sets.items():
        X = df[vars_].to_numpy(dtype="float64")
        for model_name in MODELS:
            t0 = time.time()
            for k in range(N_FOLDS):
                tr, te = folds != k, folds == k
                m = make_model(model_name).fit(X[tr], y[tr])
                p = m.predict(X[te])
                rows.append(dict(training=training, cv=cv_name, set=set_name, model=model_name, fold=k,
                                 n_train=int(tr.sum()), n_test=int(te.sum()), **scores(y[te], p)))
                if importance and set_name == "S4_+terrain" and model_name in ("RF", "XGB"):
                    sub = np.flatnonzero(te)
                    sub = np.random.default_rng(SEED + k).choice(sub, min(4000, len(sub)), replace=False)
                    pi = permutation_importance(m, X[sub], y[sub], scoring="r2", n_repeats=3,
                                                random_state=SEED, n_jobs=1)
                    imp += [dict(model=model_name, fold=k, variable=v, importance=pi.importances_mean[i])
                            for i, v in enumerate(vars_)]
            last = pd.DataFrame(rows[-N_FOLDS:])
            print(f"  [{training}/{cv_name}] {set_name:12s} {model_name:3s}  R2 {last.r2.mean():.3f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
    return rows, imp


# ------------------------------------------------------------------ plots
def plot_diagnostics(rho, sel, cg, df, folds):
    kept = sel[sel.kept].variable.tolist()
    fig, ax = plt.subplots(figsize=(11, 9.5), constrained_layout=True)
    order = [v for g in CANDIDATES.values() for v in g]
    im = ax.imshow(rho.loc[order, order], cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(order)), order, rotation=90, fontsize=7)
    ax.set_yticks(range(len(order)), [f"{v} *" if v in kept else v for v in order], fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.6, label="Spearman rho")
    ax.set_title(f"Predictor correlations (training cells); * = kept (|rho| <= {RHO_MAX})")
    fig.savefig(MAPS / "09_correlation_heatmap.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    axes[0].plot(cg.dist_km, cg["corr"], "o-", color="#2f6f3e")
    axes[0].axhline(0, color="grey", lw=0.8)
    axes[0].axvline(BLOCK_DEG * 111, color="black", ls="--", label=f"block size ~{BLOCK_DEG * 111:.0f} km")
    axes[0].set_xlabel("Distance between cells (km)")
    axes[0].set_ylabel("Correlation of maize share")
    axes[0].set_title("Spatial autocorrelation of the outcome (correlogram)")
    axes[0].legend()
    sc = axes[1].scatter(df.lon, df.lat, c=folds, s=0.3, cmap="tab10", vmin=0, vmax=9)
    axes[1].set_aspect("equal")
    axes[1].set_title(f"Spatial CV: {BLOCK_DEG} deg blocks, colour = fold")
    fig.savefig(MAPS / "09_spatial_cv_design.png", dpi=130)
    plt.close(fig)


def plot_results(summary):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True, sharey=True)
    main = summary[summary.training == "excluding_low_detection_counties"]
    colors = {"GLM": "#8c6d31", "GAM": "#bd9e39", "RF": "#3182bd", "XGB": "#e6550d"}
    for ax, cv in zip(axes, ["spatial", "random"]):
        s = main[main.cv == cv]
        xs = np.arange(len(SETS))
        for i, m in enumerate(MODELS):
            d = s[s.model == m].set_index("set").loc[list(SETS)]
            ax.errorbar(xs + (i - 1.5) * 0.12, d.r2_mean, yerr=d.r2_sd, fmt="o-", color=colors[m], label=m, capsize=3)
        ax.set_xticks(xs, list(SETS))
        ax.set_title(f"{cv.capitalize()} cross-validation")
        ax.set_ylabel("R2 on held-out folds (mean +/- SD)")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("Maize share: predictor set x algorithm (training excludes low-detection counties)")
    fig.savefig(MAPS / "09_model_comparison.png", dpi=140)
    plt.close(fig)


def plot_importance(imp):
    if imp.empty:
        return
    g = imp.groupby(["model", "variable"]).importance.mean().reset_index()
    top = g.groupby("variable").importance.mean().sort_values().tail(15).index
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    y = np.arange(len(top))
    for i, (m, c) in enumerate([("RF", "#3182bd"), ("XGB", "#e6550d")]):
        d = g[g.model == m].set_index("variable").reindex(top).importance
        ax.barh(y + (i - 0.5) * 0.4, d, height=0.4, color=c, label=m)
    ax.set_yticks(y, top)
    ax.set_xlabel("Drop in R2 when the variable is shuffled (spatial CV test folds)")
    ax.set_title("Permutation importance, set S4")
    ax.legend()
    fig.savefig(MAPS / "09_permutation_importance.png", dpi=140)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main(quick=False):
    t0 = time.time()
    df_all, n_nan = build_table()
    df = df_all[~df_all.excluded_county].reset_index(drop=True)
    if quick:  # smoke test on a subsample
        df = df.sample(8000, random_state=SEED).reset_index(drop=True)
        df_all = df_all.sample(10000, random_state=SEED).reset_index(drop=True)
    print(f"cells: {len(df_all):,} with complete predictors ({n_nan} dropped for missing values); "
          f"training (low-detection counties excluded): {len(df):,}")

    sets, rho, sel = select_predictors(df)
    for k, v in sets.items():
        print(f"  {k}: {len(v)} variables")
    cg = correlogram(df)
    cg.to_csv(TABLES / "09_correlogram.csv", index=False)
    sp = spatial_folds(df)
    plot_diagnostics(rho, sel, cg, df, sp)
    fold_sizes = pd.Series(sp).value_counts().sort_index()
    print("  spatial fold sizes:", fold_sizes.tolist())

    rows, imp = run_cv(df, sets, sp, "spatial", "excluding_low_detection_counties", importance=True)
    r2, _ = run_cv(df, sets, random_folds(df), "random", "excluding_low_detection_counties")
    r3, _ = run_cv(df_all, sets, spatial_folds(df_all), "spatial", "all_counties")
    folds = pd.DataFrame(rows + r2 + r3)
    folds.to_csv(TABLES / "09_cv_metrics_folds.csv", index=False)
    imp = pd.DataFrame(imp)
    imp.to_csv(TABLES / "09_permutation_importance.csv", index=False)

    agg = {f"{m}_{f}": (m, f) for m in ["r2", "rmse", "mae", "spearman", "auc_presence"] for f in ["mean", "sd"]}
    summary = (folds.groupby(["training", "cv", "set", "model"])
               .agg(**{k: (m, "mean" if f == "mean" else "std") for k, (m, f) in agg.items()})
               .reset_index())
    summary.to_csv(TABLES / "09_cv_metrics_summary.csv", index=False)
    plot_results(summary)
    plot_importance(imp)
    report(df_all, df, n_nan, sets, sel, cg, fold_sizes, summary, imp, time.time() - t0)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. See outputs/09_model_comparison.md")


def report(df_all, df, n_nan, sets, sel, cg, fold_sizes, summary, imp, secs):
    def piv(training, cv, metric="r2_mean"):
        s = summary[(summary.training == training) & (summary.cv == cv)]
        return s.pivot(index="set", columns="model", values=metric).loc[list(SETS), MODELS].reset_index()

    sp = piv("excluding_low_detection_counties", "spatial")
    rd = piv("excluding_low_detection_counties", "random")
    al = piv("all_counties", "spatial")
    optimism = rd.set_index("set")[MODELS] - sp.set_index("set")[MODELS]
    first_neg = cg[cg["corr"] < 0.1].dist_km.min() if (cg["corr"] < 0.1).any() else np.nan
    dropped = sel[~sel.kept][["group", "variable", "most_correlated_kept", "max_abs_rho_with_kept"]]
    top_imp = (imp.groupby("variable").importance.mean().sort_values(ascending=False).head(10).reset_index()
               if not imp.empty else pd.DataFrame())
    lines = ["# 09 - Model comparison (baseline climate)", "",
             "Generated by `analysis/09_model_comparison.py`.", "",
             f"- Cells with complete predictors: {len(df_all):,} ({n_nan} dropped: missing soil/NDVI, mostly lake shores).",
             f"- Training cells (excluding {len(EXCLUDED_COUNTIES)} low-detection counties): {len(df):,}.",
             f"- Outcome correlation falls below 0.1 at ~{first_neg:.0f} km; CV blocks are {BLOCK_DEG} deg (~{BLOCK_DEG * 111:.0f} km).",
             f"- Spatial fold sizes: {fold_sizes.tolist()}.", "",
             "## Selected predictors", ""]
    for k, v in sets.items():
        lines.append(f"- **{k}** ({len(v)}): {', '.join(v)}")
    lines += ["", "Dropped for collinearity (|rho| > 0.8):", "", md_table(dropped, ".2f"), "",
              "## R2, spatial CV (main result)", "", md_table(sp, ".3f"), "",
              "## R2, random CV (for comparison)", "", md_table(rd, ".3f"), "",
              "## Optimism of random CV (random minus spatial R2)", "", md_table(optimism.reset_index(), ".3f"), "",
              "## R2, spatial CV, trained on ALL counties (sensitivity)", "", md_table(al, ".3f"), "",
              "## AUC for presence (share >= 0.3), spatial CV", "",
              md_table(piv("excluding_low_detection_counties", "spatial", "auc_presence_mean"), ".3f"), "",
              "## Top permutation importance (S4, RF + XGB mean)", "", md_table(top_imp, ".3f") if len(top_imp) else "", "",
              "![comparison](maps/09_model_comparison.png)", "", "![importance](maps/09_permutation_importance.png)", "",
              "![cv design](maps/09_spatial_cv_design.png)", "", "![correlations](maps/09_correlation_heatmap.png)", "",
              f"Runtime: {secs / 60:.1f} min."]
    (OUTPUTS / "09_model_comparison.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)

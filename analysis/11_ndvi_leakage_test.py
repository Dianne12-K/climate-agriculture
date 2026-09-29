"""
11 - Leakage test: does NDVI add environmental information, or does it partly
     "see" the maize crop itself?

Why this matters: in script 09 the top-ranked variable was NDVI amplitude (the
seasonal swing in greenness). Over cropland, that swing is partly the crop cycle,
i.e. partly the outcome. If so, the NDVI gain in skill is inflated.

Test 1 - variants (same spatial folds as script 09, all 4 algorithms):
    S2           climate + soil (no NDVI)            reference
    S3_jf        + dry-season NDVI (Jan-Feb) only     least crop-influenced
    S3_amp       + NDVI amplitude only                most crop-influenced
    S3_both      + both (= set S3 of script 09)
Test 2 - stratification by cropland share (out-of-fold predictions, RF and XGB):
    If NDVI measures the crop, its gain over S2 should grow with the share of the
    cell that is cropland (more crop pixels -> NDVI is more "crop"). Cells are split
    into cropland-share tertiles and R2 is computed per tertile.

Reading the result:
    gain mostly from dry-season NDVI, similar across tertiles -> environmental signal
    gain mostly from amplitude, rising with cropland share     -> leakage likely

Outputs: outputs/tables/11_*.csv, outputs/maps/11_ndvi_leakage.png,
         outputs/11_ndvi_leakage_test.md
"""
import importlib
import time

import common  # noqa: F401  (sets PROJ/GDAL paths; must be first)
from common import MAPS, OUTPUTS, PROCESSED, TABLES, md_table
from modeling import MODELS, make_model

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

mc = importlib.import_module("09_model_comparison")  # same folds and scoring as script 09
N_FOLDS = mc.N_FOLDS


def main():
    t0 = time.time()
    df = pd.read_csv(PROCESSED / "model/model_table.csv.gz")
    df = df[~df.excluded_county].reset_index(drop=True)          # same rows/order as script 09
    folds = mc.spatial_folds(df)
    sel = pd.read_csv(TABLES / "09_selected_predictors.csv")
    kept = sel[sel.kept]
    s2 = kept[kept.group.isin(["climate", "soil"])].variable.tolist()
    variants = {"S2_no_ndvi": s2, "S3_jf": s2 + ["ndvi_jf"], "S3_amp": s2 + ["ndvi_amplitude"],
                "S3_both": s2 + ["ndvi_jf", "ndvi_amplitude"]}
    y = df.maize_share.to_numpy()
    rows, oof = [], {}
    for vname, vars_ in variants.items():
        X = df[vars_].to_numpy(dtype="float64")
        for algo in MODELS:
            ts = time.time()
            p_all = np.empty(len(df))
            for k in range(N_FOLDS):
                tr, te = folds != k, folds == k
                p = make_model(algo).fit(X[tr], y[tr]).predict(X[te])
                p_all[te] = p
                rows.append(dict(variant=vname, model=algo, fold=k, **mc.scores(y[te], p)))
            oof[(vname, algo)] = np.clip(p_all, 0, 1)
            print(f"  {vname:11s} {algo:3s} R2 {np.mean([r['r2'] for r in rows[-N_FOLDS:]]):.3f} "
                  f"({time.time() - ts:.0f} s)", flush=True)
    folds_df = pd.DataFrame(rows)
    folds_df.to_csv(TABLES / "11_leakage_folds.csv", index=False)

    # ---- test 1: gains over S2, paired by fold
    piv = folds_df.pivot_table(index=["model", "fold"], columns="variant", values="r2")
    gains = pd.DataFrame({v: piv[v] - piv["S2_no_ndvi"] for v in ["S3_jf", "S3_amp", "S3_both"]})
    g1 = gains.groupby("model").agg(["mean", "min", "max"]).round(4)
    g1.columns = [f"{a} {b}" for a, b in g1.columns]
    g1 = g1.reset_index()
    g1.to_csv(TABLES / "11_leakage_gains.csv", index=False)
    share_jf = (gains.groupby("model").mean()["S3_jf"] / gains.groupby("model").mean()["S3_both"]).rename("share_of_gain_from_jf_alone")
    share_amp = (gains.groupby("model").mean()["S3_amp"] / gains.groupby("model").mean()["S3_both"]).rename("share_of_gain_from_amp_alone")

    # ---- test 2: R2 by cropland-share tertile (out-of-fold)
    df["crop_tertile"] = pd.qcut(df.crop_share, 3, labels=["low", "mid", "high"])
    edges = df.groupby("crop_tertile", observed=True).crop_share.agg(["min", "max"])
    strat = []
    for algo in MODELS:
        for t in ["low", "mid", "high"]:
            m = (df.crop_tertile == t).to_numpy()
            r = {v: r2_score(y[m], oof[(v, algo)][m]) for v in variants}
            strat.append(dict(model=algo, crop_tertile=t,
                              crop_share_range=f"{edges.loc[t, 'min']:.2f}-{edges.loc[t, 'max']:.2f}",
                              r2_S2=r["S2_no_ndvi"], gain_jf=r["S3_jf"] - r["S2_no_ndvi"],
                              gain_amp=r["S3_amp"] - r["S2_no_ndvi"], gain_both=r["S3_both"] - r["S2_no_ndvi"]))
    strat = pd.DataFrame(strat)
    strat.to_csv(TABLES / "11_leakage_by_cropshare.csv", index=False)

    # correlation of NDVI with the outcome, by tertile (raw signal strength)
    corr = (df.groupby("crop_tertile", observed=True)
            .apply(lambda d: pd.Series({"rho_amp_vs_maize": d.ndvi_amplitude.corr(d.maize_share, method="spearman"),
                                        "rho_jf_vs_maize": d.ndvi_jf.corr(d.maize_share, method="spearman")}),
                   include_groups=False).reset_index())
    corr.to_csv(TABLES / "11_ndvi_outcome_correlation_by_tertile.csv", index=False)

    plot(g1, strat)
    report(variants, folds_df, g1, share_jf, share_amp, strat, corr, time.time() - t0)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. See outputs/11_ndvi_leakage_test.md")


def plot(g1, strat):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    x = np.arange(len(MODELS))
    for i, (v, c, lab) in enumerate([("S3_jf", "#74a9cf", "dry-season NDVI only"),
                                     ("S3_amp", "#e6550d", "NDVI amplitude only"),
                                     ("S3_both", "#31a354", "both")]):
        d = g1.set_index("model").loc[MODELS]
        axes[0].bar(x + (i - 1) * 0.27, d[f"{v} mean"], width=0.27, color=c, label=lab,
                    yerr=[d[f"{v} mean"] - d[f"{v} min"], d[f"{v} max"] - d[f"{v} mean"]], capsize=3)
    axes[0].set_xticks(x, MODELS)
    axes[0].axhline(0, color="grey", lw=0.8)
    axes[0].set_ylabel("R2 gain over climate + soil (spatial CV; bar = mean, whisker = fold range)")
    axes[0].set_title("Test 1: which NDVI variable carries the gain?")
    axes[0].legend(fontsize=8)
    for algo, ls in [("RF", "-"), ("XGB", "--")]:
        s = strat[strat.model == algo]
        axes[1].plot(s.crop_tertile, s.gain_amp, ls, marker="o", color="#e6550d", label=f"{algo}: amplitude only")
        axes[1].plot(s.crop_tertile, s.gain_jf, ls, marker="o", color="#74a9cf", label=f"{algo}: dry-season only")
    axes[1].axhline(0, color="grey", lw=0.8)
    axes[1].set_xlabel("Cropland share of the 1 km cell (tertile)")
    axes[1].set_ylabel("R2 gain over climate + soil within tertile")
    axes[1].set_title("Test 2: does the gain rise with cropland share?")
    axes[1].legend(fontsize=8)
    fig.savefig(MAPS / "11_ndvi_leakage.png", dpi=140)
    plt.close(fig)


def report(variants, folds_df, g1, share_jf, share_amp, strat, corr, secs):
    r2 = folds_df.pivot_table(index="variant", columns="model", values="r2").loc[list(variants), MODELS].reset_index()
    shares = pd.concat([share_jf, share_amp], axis=1).reset_index()
    lines = ["# 11 - NDVI leakage test", "",
             "Generated by `analysis/11_ndvi_leakage_test.py`. Same spatial folds as script 09.", "",
             "## R2 by NDVI variant (spatial CV, mean of 5 folds)", "", md_table(r2, ".3f"), "",
             "## Gain over climate + soil (paired by fold)", "", md_table(g1, ".3f"), "",
             "Share of the combined NDVI gain obtained by each variable alone:", "", md_table(shares, ".2f"), "",
             "## Gain by cropland-share tertile (out-of-fold predictions)", "", md_table(strat, ".3f"), "",
             "## Raw Spearman correlation of NDVI with maize share, by tertile", "", md_table(corr, ".3f"), "",
             "![leakage](maps/11_ndvi_leakage.png)", "", f"Runtime: {secs / 60:.1f} min."]
    (OUTPUTS / "11_ndvi_leakage_test.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

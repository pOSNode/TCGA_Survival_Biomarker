"""
Cancer gene-expression survival and biomarker analysis.

Workflow:
  load cohort -> overall Kaplan-Meier -> univariate Cox screen across genes
  (hazard ratio per SD of expression, with BH-FDR) -> Kaplan-Meier for the
  top biomarker (median high vs low, log-rank) -> multivariate Cox adjusting
  for clinical covariates -> figures + results tables.

Runs on any cohort returned by src.data.load_data (TCGA via cBioPortal, local
files, or the packaged breast-cancer fallback).
"""
from __future__ import annotations
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

from .data import load_data


def _save(figdir: str, name: str):
    path = os.path.join(figdir, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"[fig] {path}")


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    return out


def _clean(clin: pd.DataFrame, expr: pd.DataFrame):
    """Align, drop samples with missing survival, z-score expression."""
    clin = clin.dropna(subset=["duration", "event"])
    clin = clin[clin["duration"] > 0]
    common = clin.index.intersection(expr.index)
    clin, expr = clin.loc[common].copy(), expr.loc[common].copy()
    z = (expr - expr.mean()) / expr.std(ddof=0)
    z = z.loc[:, z.std(ddof=0) > 0].fillna(0.0)
    return clin, z


# ------------------------------------------------------------------------- overall KM
def km_overall(clin: pd.DataFrame, figdir: str):
    kmf = KaplanMeierFitter()
    kmf.fit(clin["duration"], clin["event"], label="Whole cohort")
    ax = kmf.plot_survival_function(ci_show=True)
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Survival probability")
    ax.set_title(f"Overall survival (n={len(clin)}, events={int(clin['event'].sum())})")
    _save(figdir, "km_overall.png")
    return float(kmf.median_survival_time_)


# ------------------------------------------------------------------- univariate screen
def univariate_screen(clin: pd.DataFrame, z: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for gene in z.columns:
        df = pd.DataFrame({"duration": clin["duration"].values,
                           "event": clin["event"].values,
                           "expr": z[gene].values})
        try:
            cph = CoxPHFitter().fit(df, "duration", "event")
            s = cph.summary.loc["expr"]
            rows.append({"gene": gene, "hr": float(np.exp(s["coef"])),
                         "hr_lower": float(np.exp(s["coef lower 95%"])),
                         "hr_upper": float(np.exp(s["coef upper 95%"])),
                         "p": float(s["p"]),
                         "c_index": float(cph.concordance_index_)})
        except Exception:
            continue
    res = pd.DataFrame(rows)
    res["fdr"] = _bh_fdr(res["p"].values)
    return res.sort_values("p").reset_index(drop=True)


def plot_screen(res: pd.DataFrame, figdir: str, n_top: int = 12):
    top = res.head(n_top).iloc[::-1]
    y = np.arange(len(top))
    colors = ["#c0392b" if h > 1 else "#2c6fbb" for h in top["hr"]]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(top) + 1.5))
    ax.errorbar(top["hr"], y,
                xerr=[top["hr"] - top["hr_lower"], top["hr_upper"] - top["hr"]],
                fmt="none", ecolor="grey", lw=1, capsize=3, zorder=1)
    ax.scatter(top["hr"], y, c=colors, s=40, zorder=2)
    ax.axvline(1.0, color="black", ls="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(top["gene"])
    ax.set_xlabel("Hazard ratio per SD of expression (95% CI)")
    ax.set_title(f"Top univariate prognostic genes (n={len(top)})")
    _save(figdir, "hr_screen.png")


# --------------------------------------------------------------- biomarker KM + logrank
def km_biomarker(clin: pd.DataFrame, expr: pd.DataFrame, gene: str, figdir: str):
    med = expr[gene].median()
    high = expr[gene] > med
    lr = logrank_test(clin["duration"][high], clin["duration"][~high],
                      clin["event"][high], clin["event"][~high])
    kmf = KaplanMeierFitter()
    ax = None
    for mask, label in [(high, f"{gene} high"), (~high, f"{gene} low")]:
        kmf.fit(clin["duration"][mask], clin["event"][mask], label=label)
        ax = kmf.plot_survival_function(ax=ax, ci_show=False)
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Survival probability")
    ax.set_title(f"Survival by {gene} expression  (log-rank p = {lr.p_value:.1e})")
    _save(figdir, "km_biomarker.png")
    return float(lr.p_value)


# ---------------------------------------------------------------------- multivariate Cox
def multivariate_cox(clin: pd.DataFrame, z: pd.DataFrame, gene: str, figdir: str):
    covars = [c for c in ["age", "size", "grade", "er_positive"] if c in clin]
    df = pd.DataFrame({"duration": clin["duration"], "event": clin["event"],
                       gene: z[gene]})
    for c in covars:
        df[c] = pd.to_numeric(clin[c], errors="coerce")
    df = df.dropna()
    cph = CoxPHFitter().fit(df, "duration", "event")

    s = cph.summary
    terms = list(s.index)[::-1]
    hr = np.exp(s["coef"])[terms]
    lo = np.exp(s["coef lower 95%"])[terms]
    hi = np.exp(s["coef upper 95%"])[terms]
    y = np.arange(len(terms))
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(terms) + 1.5))
    ax.errorbar(hr, y, xerr=[hr - lo, hi - hr], fmt="o", color="#2c3e50",
                ecolor="grey", capsize=3)
    ax.axvline(1.0, color="black", ls="--", lw=1)
    ax.set_yticks(y); ax.set_yticklabels(terms)
    ax.set_xlabel("Adjusted hazard ratio (95% CI)")
    ax.set_title(f"Multivariate Cox model  (C-index = {cph.concordance_index_:.3f})")
    _save(figdir, "forest_multivariate.png")
    return cph.summary, float(cph.concordance_index_)


# ------------------------------------------------------------------------------- driver
def run_analysis(clin, expr, source, figdir, outdir=None, n_top=12):
    clin, z = _clean(clin, expr)
    print(f"[data] source={source}  samples={len(clin)}  genes={z.shape[1]}  "
          f"events={int(clin['event'].sum())}")

    median_os = km_overall(clin, figdir)
    screen = univariate_screen(clin, z)
    plot_screen(screen, figdir, n_top=n_top)

    top_gene = screen.iloc[0]["gene"]
    lr_p = km_biomarker(clin, z, top_gene, figdir)
    mv_summary, cidx = multivariate_cox(clin, z, top_gene, figdir)

    print(f"[result] median OS = {median_os:.1f} months")
    print(f"[result] top prognostic gene = {top_gene} "
          f"(HR={screen.iloc[0]['hr']:.2f}, FDR={screen.iloc[0]['fdr']:.1e})")
    print(f"[result] log-rank p (median split) = {lr_p:.1e}")
    print(f"[result] multivariate C-index = {cidx:.3f}")

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        screen.to_csv(os.path.join(outdir, "univariate_screen.csv"), index=False)
        mv_summary.to_csv(os.path.join(outdir, "multivariate_cox.csv"))
        print(f"[out] tables written to {outdir}")
    return screen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="auto",
                    choices=["auto", "tcga", "local", "fallback"])
    ap.add_argument("--study", default="brca_tcga_pan_can_atlas_2018")
    ap.add_argument("--figdir", default="figures")
    ap.add_argument("--outdir", default="results")
    # for --source local
    ap.add_argument("--expr", help="expression matrix (samples x genes)")
    ap.add_argument("--clinical", help="clinical table with survival columns")
    ap.add_argument("--duration-col", default="OS_MONTHS")
    ap.add_argument("--event-col", default="OS_STATUS")
    ap.add_argument("--sep", default="\t")
    args = ap.parse_args()

    os.makedirs(args.figdir, exist_ok=True)
    if args.source in ("auto", "tcga"):
        kwargs = {"study_id": args.study}
    elif args.source == "local":
        kwargs = {"expr_path": args.expr, "clinical_path": args.clinical,
                  "duration_col": args.duration_col, "event_col": args.event_col,
                  "sep": args.sep}
    else:
        kwargs = {}
    clin, expr, source = load_data(source=args.source, **kwargs)
    run_analysis(clin, expr, source, args.figdir, outdir=args.outdir)
    print("[done] figures in", args.figdir)


if __name__ == "__main__":
    main()

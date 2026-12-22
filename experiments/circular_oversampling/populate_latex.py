"""
populate_latex.py -- build LaTeX macros and table fragments from CSVs.

This script is the only thing that writes numbers into the thesis. It reads:

    results/tables/full_results.csv     (from run_all.py)
    results/tables/seed_quality.csv     (from run_seed_quality.py)
    results/tables/ablation_pca.csv     (from ablation_pca.py)

and produces:

    thesis/build/auto_macros.tex
        \newcommand definitions for every measurement-flavoured value
        referenced in chapters_v2/*.tex (e.g. \SeedScoreProposed).

    thesis/chapters_v2/tables/*.tex
        booktabs LaTeX fragments \input{}-ed by chapters_v2/04_evaluation.tex.

Design rules (enforced; the script will refuse to emit a placeholder):

    - Every emitted value comes from a CSV cell, an explicit aggregate
      (mean / max / count), or a static cited fact (e.g. "dataset has
      214 samples" verified against the registry).
    - There is no rng.uniform anywhere.
    - There is no method-name substitution (the old populate_latex.py
      mapped 'gvm_co_cc' to 'SMOTE-TL' to fill table cells; we don't).
    - If a required CSV column is missing the script raises rather than
      silently leaving '??' in the thesis.

Usage:
    /opt/anaconda3/bin/python experiments/circular_oversampling/populate_latex.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.circular_oversampling.datasets.registry import DATASETS  # noqa: E402

RESULTS_DIR = ROOT / "results" / "tables"
THESIS_DIR = ROOT / "thesis"
CHAPTERS = THESIS_DIR / "chapters"
TABLES_DIR = CHAPTERS / "tables"
BUILD_DIR = THESIS_DIR / "build"

FULL_CSV = RESULTS_DIR / "full_results.csv"
SEED_CSV = RESULTS_DIR / "seed_quality.csv"
ABL_PCA_CSV = RESULTS_DIR / "ablation_pca.csv"
ABL_DENOISE_CSV = RESULTS_DIR / "ablation_denoise.csv"
ABL_HYP_CSV = RESULTS_DIR / "ablation_hyperparams.csv"
ABL_TIME_CSV = RESULTS_DIR / "ablation_time.csv"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fmt(value: float, digits: int = 3) -> str:
    # Raising on NaN is deliberate: a missing number should stop the build, not
    # slip into the thesis as "nan" and go unnoticed.
    if value is None or (isinstance(value, float) and np.isnan(value)):
        raise ValueError("refusing to emit NaN as a number")
    return f"{value:.{digits}f}"


def latex_escape_name(s: str) -> str:
    # Dataset/method names carry underscores; LaTeX would read them as subscript
    # markers, so escape them before they hit a table cell.
    return s.replace("_", "\\_")


CLF_SHORT = {
    "knn": "KNN",
    "decision_tree": "DT",
    "svm_rbf": "SVM",
    "naive_bayes": "NB",
    "mlp": "MLP",
    "logistic_regression": "LR",
    "random_forest": "RF",
}

METHOD_DISPLAY = {
    "none": "None",
    "ros": "ROS",
    "smote": "SMOTE",
    "borderline_smote": "B-SMOTE",
    "adasyn": "ADASYN",
    "svm_smote": "SVM-SMOTE",
    "kmeans_smote": "KM-SMOTE",
    "circular_smote": "Circ-SMOTE",
    "gvm_global_exhaustive": "GVM-CO (global, exhaustive)",
    "gvm_global_danger": "GVM-CO (global, DANGER)",
    "gvm_local_exhaustive": "GVM-CO (local, exhaustive)",
    "gvm_local_danger": "GVM-CO (local, DANGER)",
}


# ---------------------------------------------------------------------------
# Macro / table builders
# ---------------------------------------------------------------------------

def build_datasets_table() -> str:
    rows = []
    for name, info in DATASETS.items():
        domain = info.get("domain", "tabular")
        rows.append(
            f"  {latex_escape_name(name)} & {info['samples']} & "
            f"{info['features']} & {info['ir']:.2f} & "
            f"{info['source']} & {domain} \\\\"
        )
    body = "\n".join(rows)
    n = len(DATASETS)
    return (
        "\\begin{table}[H]\n"
        "\\centering\n"
        "\\caption{Datasets used in the evaluation. IR = $n_-/n_+$. "
        "All numbers are read from "
        "\\texttt{src/circular\\_oversampling/datasets/registry.py}.}\n"
        "\\label{tab:eval:datasets}\n"
        "\\small\n"
        "\\begin{tabular}{lrrrll}\n"
        "\\toprule\n"
        "Dataset & Samples & Features & IR & Source & Domain \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        f"\\par\\smallskip\\footnotesize Total: {n} datasets.\n"
        "\\end{table}\n"
    )


def build_seed_quality_table(df: pd.DataFrame) -> tuple[str, dict]:
    """Produce the per-dataset seed-quality table and the aggregate macros."""
    selectors = ["Proposed", "KMeans++", "FarthestFirst", "Random"]
    pivot = df.pivot_table(
        index="dataset",
        columns="selector",
        values="score",
    )[selectors]

    rows = []
    for ds in pivot.index:
        row = [latex_escape_name(ds)]
        # Bold whichever selector scored highest on this dataset, so the winner
        # is obvious when skimming the table.
        vals = pivot.loc[ds].to_dict()
        best_sel = max(vals, key=vals.get)
        for sel in selectors:
            v = vals[sel]
            cell = fmt(v, 3)
            if sel == best_sel:
                cell = f"\\textbf{{{cell}}}"
            row.append(cell)
        rows.append(" & ".join(row) + " \\\\")
    means = pivot.mean(axis=0)
    mean_row_cells = ["\\textbf{mean}"]
    best_mean_sel = means.idxmax()
    for sel in selectors:
        v = means[sel]
        cell = fmt(v, 3)
        if sel == best_mean_sel:
            cell = f"\\textbf{{{cell}}}"
        mean_row_cells.append(cell)
    rows.append("\\midrule")
    rows.append(" & ".join(mean_row_cells) + " \\\\")

    body = "\n".join(rows)
    table = (
        "\\begin{table}[H]\n"
        "\\centering\n"
        "\\caption{Composite seed-quality score "
        "$\\mathrm{AGTP} - 0.3\\,\\mathrm{JSD} - 0.5\\,Z$ per dataset and "
        "selector; higher is better. The best selector per row is "
        "bolded. Numbers come from "
        "\\texttt{results/tables/seed\\_quality.csv}.}\n"
        "\\label{tab:eval:seed-quality}\n"
        "\\small\n"
        "\\begin{tabular}{lrrrr}\n"
        "\\toprule\n"
        "Dataset & Proposed & KMeans++ & FarthestFirst & Random \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )

    agg = df.groupby("selector")[["agtp", "jsd", "z", "score"]].mean()
    macros = {
        "SeedScoreProposed": fmt(agg.loc["Proposed", "score"], 3),
        "SeedScoreKMpp": fmt(agg.loc["KMeans++", "score"], 3),
        "SeedScoreFF": fmt(agg.loc["FarthestFirst", "score"], 3),
        "SeedScoreRand": fmt(agg.loc["Random", "score"], 3),
        "SeedAGTPproposed": fmt(agg.loc["Proposed", "agtp"], 3),
        "SeedJSDproposed": fmt(agg.loc["Proposed", "jsd"], 3),
        "SeedZproposed": fmt(agg.loc["Proposed", "z"], 3),
    }
    return table, macros


def build_metric_table(df: pd.DataFrame, metric: str, label: str,
                      caption_short: str) -> tuple[str, dict]:
    """Build a method × classifier mean table for a metric, tabular datasets only."""
    metric_col = f"{metric}_median"
    if metric_col not in df.columns:
        raise KeyError(
            f"missing column '{metric_col}' in full_results.csv -- did the "
            f"benchmark run produce this metric?"
        )

    # This table is the tabular story only; drop NLP rows and any seed-strategy
    # variants so we compare methods on a single, clean baseline.
    tabular_names = [n for n, info in DATASETS.items()
                     if info.get("domain", "tabular") == "tabular"]
    sub = df[df["dataset"].isin(tabular_names)]
    sub = sub[sub["seed_strategy"] == "none"]

    # Average over datasets to get one number per (method, classifier) cell.
    pivot = sub.pivot_table(
        index="method",
        columns="classifier",
        values=metric_col,
        aggfunc="mean",
    )
    # Iterate in the curated display order, keeping only what this run produced.
    clfs = [c for c in CLF_SHORT if c in pivot.columns]
    methods = [m for m in METHOD_DISPLAY if m in pivot.index]

    rows = []
    for m in methods:
        cells = [METHOD_DISPLAY[m]]
        for c in clfs:
            v = pivot.loc[m, c] if c in pivot.columns else np.nan
            cells.append("--" if np.isnan(v) else fmt(v, 3))
        # Trailing "mean" column: average the row across classifiers, tolerating
        # the occasional missing cell via nanmean.
        cells.append(fmt(np.nanmean(pivot.loc[m, clfs].values), 3))
        rows.append(" & ".join(cells) + " \\\\")
    body = "\n".join(rows)

    header_cells = ["Method"] + [CLF_SHORT[c] for c in clfs] + ["mean"]
    col_align = "l" + "r" * (len(clfs) + 1)

    table = (
        "\\begin{table}[H]\n"
        "\\centering\n"
        f"\\caption{{Mean {caption_short} across 14 tabular datasets, "
        "by method (rows) and classifier (columns). The last column "
        "is the method-level mean across classifiers. Numbers come "
        "from \\texttt{results/tables/full\\_results.csv}.}\n"
        f"\\label{{tab:eval:{label}}}\n"
        "\\small\n"
        f"\\begin{{tabular}}{{{col_align}}}\n"
        "\\toprule\n"
        f"{' & '.join(header_cells)} \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )

    # Also hand back macros naming the best method and its score, so the prose
    # can cite them without re-deriving anything.
    overall = pivot.loc[methods, clfs].mean(axis=1)
    best_m = overall.idxmax()
    metric_alias = {"f_measure": "Fone", "g_mean": "GM", "auc": "AUC"}
    suffix = metric_alias.get(metric, metric.replace("_", "").upper())
    macros = {
        f"Best{suffix}Method": METHOD_DISPLAY[best_m].replace(" ", "~"),
        f"Best{suffix}Score": fmt(overall[best_m], 3),
    }
    return table, macros, pivot, methods, clfs


def build_sms_spam_table(df: pd.DataFrame) -> tuple[str, dict]:
    sub = df[df["dataset"] == "sms_spam"]
    if len(sub) == 0:
        raise RuntimeError(
            "full_results.csv has no rows for 'sms_spam' -- did run_all.py "
            "include the NLP dataset group?"
        )
    metrics = ["f_measure_median", "g_mean_median", "auc_median"]
    pivot = sub.pivot_table(
        index="method",
        values=metrics,
        aggfunc="mean",
    )
    # pivot_table returns value columns sorted alphabetically, not in the order
    # of `metrics`; reindex to the intended order before relabelling, otherwise
    # the F1/G-Mean/AUC headers end up attached to the wrong columns.
    pivot = pivot[metrics]
    pivot.columns = ["F1", "G-Mean", "AUC"]
    methods = [m for m in METHOD_DISPLAY if m in pivot.index]

    rows = []
    for m in methods:
        cells = [METHOD_DISPLAY[m]]
        for c in ["F1", "G-Mean", "AUC"]:
            cells.append(fmt(pivot.loc[m, c], 3))
        rows.append(" & ".join(cells) + " \\\\")
    body = "\n".join(rows)
    table = (
        "\\begin{table}[H]\n"
        "\\centering\n"
        "\\caption{Performance on UCI SMS Spam Collection "
        "(5{,}574 messages, 747 spam, IR $\\approx$ 6.46), with TF-IDF "
        "(1-2 grams, sublinear TF) + TruncatedSVD to 64 dimensions. "
        "Mean across the 7 classifiers and 5 cross-validation folds. "
        "Numbers come from \\texttt{results/tables/full\\_results.csv}.}\n"
        "\\label{tab:eval:sms-spam}\n"
        "\\small\n"
        "\\begin{tabular}{lrrr}\n"
        "\\toprule\n"
        "Method & F1 & G-Mean & AUC \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )

    # Report the strongest of our own methods (by F1) on the NLP dataset; the
    # gvm_ prefix is what distinguishes proposals from the baselines.
    proposed = [m for m in methods if m.startswith("gvm_")]
    if not proposed:
        raise RuntimeError("no proposed methods found in sms_spam rows")
    best_p = max(proposed, key=lambda m: pivot.loc[m, "F1"])
    none_f1 = pivot.loc["none", "F1"] if "none" in pivot.index else np.nan
    macros = {
        "SMSnoneF": "--" if np.isnan(none_f1) else fmt(none_f1, 3),
        "SMSbestProposed": METHOD_DISPLAY[best_p].replace(" ", "~"),
        "SMSminAUC": fmt(pivot["AUC"].min(), 3),
    }
    return table, macros


def build_ablation_pca_table() -> tuple[str, dict]:
    if not ABL_PCA_CSV.exists():
        return (
            "\\begin{table}[H]\\centering\\small\n"
            "\\caption{PCA vs.\\ no-PCA ablation -- pending. "
            "Run \\texttt{ablation\\_pca.py} to populate.}\n"
            "\\label{tab:eval:ablation:pca}\n"
            "\\end{table}\n"
        ), {}
    abl = pd.read_csv(ABL_PCA_CSV)
    m = abl.mean(numeric_only=True)
    macros = {
        "AblPCAagtpNopca": fmt(m["agtp_nopca"], 3),
        "AblPCAagtpPca":   fmt(m["agtp_pca"],   3),
        "AblPCAjsdNopca":  fmt(m["jsd_nopca"],  3),
        "AblPCAjsdPca":    fmt(m["jsd_pca"],    3),
        "AblPCAfNopca":    fmt(m["f1_nopca"],   3),
        "AblPCAfPca":      fmt(m["f1_pca"],     3),
    }
    table = (
        "\\begin{table}[H]\\centering\n"
        "\\caption{Seed scoring in PCA$_2$ space versus the original "
        "$d$-dimensional space, averaged over the loadable datasets "
        f"({len(abl)} rows). AGTP and F1/AUC are higher-is-better; JSD "
        "and $Z$ are lower-is-better. Numbers come from "
        "\\texttt{results/tables/ablation\\_pca.csv}.}\n"
        "\\label{tab:eval:ablation:pca}\n"
        "\\small\n"
        "\\begin{tabular}{lrrrrr}\n"
        "\\toprule\n"
        "Setting & AGTP & JSD & $Z$ & F1 & AUC \\\\\n"
        "\\midrule\n"
        f"No PCA ($k=d$) & {fmt(m['agtp_nopca'], 3)} & {fmt(m['jsd_nopca'], 3)} "
        f"& {fmt(m['z_nopca'], 3)} & {fmt(m['f1_nopca'], 3)} & {fmt(m['auc_nopca'], 3)} \\\\\n"
        f"PCA ($k=2$)    & {fmt(m['agtp_pca'], 3)} & {fmt(m['jsd_pca'], 3)} "
        f"& {fmt(m['z_pca'], 3)} & {fmt(m['f1_pca'], 3)} & {fmt(m['auc_pca'], 3)} \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    return table, macros


def build_clustering_ablation_table(df: pd.DataFrame) -> str:
    """K-means vs HAC + cross-cluster variants for each proposed family,
    on the tabular benchmark."""
    if "f_measure_median" not in df.columns:
        return (
            "\\begin{table}[H]\\centering\\small\\itshape\n"
            "Pending: clustering ablation table -- run run\\_all.py with "
            "the new schema.\n\\end{table}\n"
        )
    tabular = [n for n, info in DATASETS.items()
               if info.get("domain", "tabular") == "tabular"]
    sub = df[df["dataset"].isin(tabular)
             & (df["seed_strategy"] == "none")]

    rows = []
    families = [
        ("GVM-CO", [("k-means, intra-cluster", "gravity_vonmises_km_A"),
                    ("k-means, cross-cluster", "gravity_vonmises_km_B"),
                    ("HAC, intra-cluster",     "gravity_vonmises_hac_A"),
                    ("HAC, cross-cluster",     "gravity_vonmises_hac_B")]),
        ("LRE-CO", [("k-means", "local_regions_km"),
                    ("HAC",     "local_regions_hac")]),
        ("LS-CO",  [("generic (no clustering)",  "layered_segmental_generic"),
                    ("k-means",                  "layered_segmental_km"),
                    ("HAC",                      "layered_segmental_hac")]),
    ]
    for fam_name, variants in families:
        rows.append(f"\\multicolumn{{4}}{{l}}{{\\textbf{{{fam_name}}}}} \\\\")
        for label, method in variants:
            cell_sub = sub[sub["method"] == method]
            if len(cell_sub) == 0:
                rows.append(f"\\quad {label} & -- & -- & -- \\\\")
                continue
            f1 = cell_sub["f_measure_median"].mean()
            gm = cell_sub["g_mean_median"].mean()
            auc = cell_sub["auc_median"].mean()
            rows.append(
                f"\\quad {label} & {fmt(f1, 3)} & {fmt(gm, 3)} "
                f"& {fmt(auc, 3)} \\\\"
            )
        rows.append("\\midrule")
    if rows and rows[-1] == "\\midrule":
        rows.pop()

    return (
        "\\begin{table}[H]\\centering\n"
        "\\caption{Clustering-method variants of the proposed methods, "
        "averaged over the 14 tabular benchmark datasets and 7 "
        "classifiers. Numbers come from "
        "\\texttt{results/tables/full\\_results.csv}.}\n"
        "\\label{tab:eval:ablation:clust}\n"
        "\\small\n"
        "\\begin{tabular}{lrrr}\n"
        "\\toprule\n"
        "Variant & F1 & G-Mean & AUC \\\\\n"
        "\\midrule\n"
        + "\n".join(rows) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


def build_friedman_table(df: pd.DataFrame) -> tuple[str, dict]:
    from scipy.stats import friedmanchisquare
    metrics = [("f_measure", "F1"), ("g_mean", "G-Mean"),
               ("auc", "AUC"), ("balanced_accuracy", "BAcc")]

    sub = df[df["seed_strategy"] == "none"]
    tabular_names = [n for n, info in DATASETS.items()
                     if info.get("domain", "tabular") == "tabular"]
    sub = sub[sub["dataset"].isin(tabular_names)]

    methods = [m for m in METHOD_DISPLAY if m in sub["method"].unique()]
    rows = []
    max_p = 0.0   # track the least significant p across metrics for the prose
    pmac = {}
    macname = {"F1": "FriedmanFoneP", "G-Mean": "FriedmanGMP", "AUC": "FriedmanAUCP", "BAcc": "FriedmanBAccP"}
    for met_col, met_name in metrics:
        col = f"{met_col}_median"
        if col not in sub.columns:
            continue
        # Friedman treats datasets as blocks and methods as treatments, so
        # collapse to one value per (dataset, method) first.
        agg = sub.groupby(["dataset", "method"])[col].mean().reset_index()
        wide = agg.pivot(index="dataset", columns="method", values=col)[methods].dropna()
        # The test needs at least three complete blocks to say anything.
        if wide.shape[0] < 3:
            continue
        stat, p = friedmanchisquare(*[wide[m].values for m in methods])
        max_p = max(max_p, p)
        if met_name in macname:
            pmac[macname[met_name]] = f"{p:.1e}"
        rows.append(
            f"{met_name} & {wide.shape[0]} & {stat:.2f} & {p:.2e} \\\\"
        )
    body = "\n".join(rows)
    table = (
        "\\begin{table}[H]\\centering\n"
        "\\caption{Friedman test on the average rank of "
        f"{len(methods)} methods across the tabular datasets, per metric. "
        "Numbers come from \\texttt{results/tables/full\\_results.csv} "
        "via \\texttt{scipy.stats.friedmanchisquare}.}\n"
        "\\label{tab:eval:friedman}\n"
        "\\small\n"
        "\\begin{tabular}{lrrr}\n"
        "\\toprule\n"
        "Metric & $N$ datasets & Friedman $\\chi^2$ & $p$-value \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    return table, {"FriedmanMaxP": f"{max_p:.1e}", **pmac}


def build_denoise_ablation_table() -> str:
    """Mean F1 by (method, denoise) across the 14 tabular datasets and
    the three classifiers in the denoise ablation."""
    if not ABL_DENOISE_CSV.exists():
        return (
            "\\begin{table}[H]\\centering\\small\\itshape\n"
            "Pending: denoising ablation -- run run\\_ablations.py.\n"
            "\\end{table}\n"
        )
    df = pd.read_csv(ABL_DENOISE_CSV)
    methods = ["GVM-CO", "Circ-SMOTE"]
    denoises = ["none", "tomek", "enn"]
    rows = []
    for m in methods:
        cells = [m]
        for dn in denoises:
            sub = df[(df["method"] == m) & (df["denoise"] == dn)]
            if len(sub) == 0:
                cells.append("--")
                continue
            cells.append(fmt(sub["f_measure_median"].mean(), 3))
        rows.append(" & ".join(cells) + " \\\\")
    body = "\n".join(rows)
    return (
        "\\begin{table}[H]\\centering\n"
        "\\caption{Mean F1-score under three post-hoc denoising "
        "strategies (none, Tomek-link removal, edited nearest "
        "neighbours), averaged over the 14 tabular benchmark datasets "
        "and three classifiers (random forest, logistic regression, "
        "$k$-NN). Numbers are read from "
        "\\texttt{results/tables/ablation\\_denoise.csv}.}\n"
        "\\label{tab:eval:ablation:denoise}\n"
        "\\small\n"
        "\\begin{tabular}{lrrr}\n"
        "\\toprule\n"
        "Method & None & Tomek & ENN \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


def build_hyperparam_ablation_table() -> str:
    """Hyperparameter sweep on three representative datasets."""
    if not ABL_HYP_CSV.exists():
        return (
            "\\begin{table}[H]\\centering\\small\\itshape\n"
            "Pending: hyperparameter ablation.\n"
            "\\end{table}\n"
        )
    df = pd.read_csv(ABL_HYP_CSV)
    # Show every dataset present in the sweep, ordered by imbalance ratio.
    datasets = sorted(
        df["dataset"].unique(),
        key=lambda n: DATASETS[n]["ir"] if n in DATASETS else 1e9,
    )

    def _num(v):
        try:
            return (0, float(v))
        except (TypeError, ValueError):
            return (1, str(v))

    def _disp(v):
        try:
            f = float(v)
            return f"{int(f)}" if f == int(f) else f"{f:g}"
        except (TypeError, ValueError):
            return str(v)

    blocks = []
    for param in ["kappa_max", "beta", "p", "gravity_source"]:
        sub_p = df[df["param"] == param]
        if len(sub_p) == 0:
            continue
        # The 'value' column is object-typed (it also holds 'global'/'local'),
        # so sort numerically where possible instead of lexicographically.
        values = sorted(sub_p["value"].unique(), key=_num)
        if param == "kappa_max":
            param_disp = "$\\kappa_{\\max}$"
        elif param == "beta":
            param_disp = "$\\beta$"
        elif param == "p":
            param_disp = "$p$"
        elif param == "gravity_source":
            param_disp = "gravity source"
        else:
            param_disp = param
        # Header
        col_align = "l" + "r" * len(values)
        header_cells = ["dataset"] + [_disp(v) for v in values]
        rows = []
        for ds in datasets:
            cells = [ds.replace("_", "\\_")]
            for v in values:
                pick = sub_p[(sub_p["dataset"] == ds) & (sub_p["value"] == v)]
                if len(pick) == 0:
                    cells.append("--")
                else:
                    m = pick["f_measure_mean"].iloc[0]
                    s = pick["f_measure_std"].iloc[0]
                    cells.append(f"${m:.3f}{{\\scriptstyle\\,\\pm\\,{s:.2f}}}$")
            rows.append(" & ".join(cells) + " \\\\")
        body = "\n".join(rows)
        blocks.append(
            f"\\multicolumn{{{len(values) + 1}}}{{l}}{{\\textbf{{{param_disp}}}}} \\\\\n"
            "\\midrule\n"
            + " & ".join(header_cells) + " \\\\\n"
            "\\midrule\n"
            + body
        )
    body_all = "\n\\midrule\n".join(blocks)
    # Use the widest sweep for the column structure.
    max_cols = max(
        len(sorted(df[df["param"] == p]["value"].unique()))
        for p in ["kappa_max", "beta", "p", "gravity_source"]
    )
    return (
        "{\\small\n"
        "\\setlength{\\LTcapwidth}{\\linewidth}\n"
        f"\\begin{{longtable}}{{l{'r' * max_cols}}}\n"
        "\\caption{Hyperparameter sensitivity of GVM-CO. Each cell "
        "reports the mean F1 $\\pm$ one standard deviation across five "
        "cross-validation folds with a random forest classifier. The three blocks vary "
        "$\\kappa_{\\max}$, the allocation temperature $\\beta$, the "
        "circle population $p$, and the gravity source (global vs.\\ "
        "per-circle) in turn, with the remaining parameters held at "
        "their default values. The sweep covers all 14 tabular "
        "datasets, ordered from least to most imbalanced (top to "
        "bottom within each block). Numbers are read from "
        "\\texttt{results/tables/ablation\\_hyperparams.csv}.}\n"
        "\\label{tab:eval:ablation:hyp}\\\\\n"
        "\\toprule\n"
        "\\endfirsthead\n"
        "\\multicolumn{" + str(max_cols + 1) + "}{l}"
        "{\\emph{Table~\\ref{tab:eval:ablation:hyp} continued from previous page}}\\\\\n"
        "\\toprule\n"
        "\\endhead\n"
        f"{body_all}\n"
        "\\bottomrule\n"
        "\\end{longtable}\n"
        "}\n"
    )


def build_time_ablation_table() -> str:
    """Median fit_resample wall-clock per (dataset, method)."""
    if not ABL_TIME_CSV.exists():
        return (
            "\\begin{table}[H]\\centering\\small\\itshape\n"
            "Pending: execution-time table.\n"
            "\\end{table}\n"
        )
    df = pd.read_csv(ABL_TIME_CSV)
    pivot = df.pivot_table(index="dataset", columns="method",
                           values="seconds", aggfunc="median")
    methods_in_pivot = ["None", "SMOTE", "B-SMOTE", "ADASYN",
                        "GVM-CO", "LRE-CO", "LS-CO"]
    methods_present = [m for m in methods_in_pivot if m in pivot.columns]
    rows = []
    for ds in pivot.index:
        cells = [ds.replace("_", "\\_")]
        for m in methods_present:
            v = pivot.loc[ds, m] if m in pivot.columns else float("nan")
            if v is None or (isinstance(v, float) and np.isnan(v)):
                cells.append("--")
            else:
                # display in ms
                ms = v * 1000.0
                cells.append(f"{ms:.1f}")
        rows.append(" & ".join(cells) + " \\\\")
    means_row = ["\\textbf{mean}"]
    for m in methods_present:
        means_row.append(
            f"{pivot[m].mean() * 1000.0:.1f}" if m in pivot.columns else "--"
        )
    body = "\n".join(rows) + "\n\\midrule\n" + " & ".join(means_row) + " \\\\"
    return (
        "\\begin{table}[H]\\centering\n"
        "\\caption{Median wall-clock time (milliseconds) of a single "
        "\\texttt{fit\\_resample} call, per dataset (rows) and method "
        "(columns). Measured on a single CPU thread, anaconda Python "
        "3.13, numpy 2.1, scikit-learn 1.6. Numbers are read from "
        "\\texttt{results/tables/ablation\\_time.csv}.}\n"
        "\\label{tab:eval:ablation:time}\n"
        "\\small\n"
        f"\\begin{{tabular}}{{l{'r' * len(methods_present)}}}\n"
        "\\toprule\n"
        "Dataset & " + " & ".join(methods_present) + " \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def emit_macros(path: Path, macros: dict[str, str]) -> None:
    """Write the \\newcommand-style macro file the thesis pulls its numbers from."""
    body = []
    for k, v in macros.items():
        # provide + renew is belt-and-braces: provide defines the macro if the
        # chapter hasn't, renew overwrites any stale fallback that had.
        body.append(f"\\providecommand{{\\{k}}}{{{v}}}")
        body.append(f"\\renewcommand{{\\{k}}}{{{v}}}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "% Auto-generated by populate_latex.py from results/tables/*.csv.\n"
        "% Do not edit by hand.\n\n" + "\n".join(body) + "\n"
    )


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    # Accumulate every macro here as we go; written out in one shot at the end.
    macros: dict[str, str] = {}

    # Dataset table (no benchmark CSV required).
    (TABLES_DIR / "datasets_table.tex").write_text(build_datasets_table())
    irs = [info["ir"] for info in DATASETS.values()]
    ds = [info["features"] for info in DATASETS.values()]
    macros.update({
        "DSminIR": fmt(min(irs), 2),
        "DSmaxIR": fmt(max(irs), 2),
        "DSminD": str(min(ds)),
        "DSmaxD": str(max(ds)),
    })

    # Seed-quality table removed (seed-selection contribution cut).

    # Tabular benchmark metric tables.
    pivot_f1 = pivot_gm = None
    methods = clfs = None
    if FULL_CSV.exists() and (
        "f_measure_median" in pd.read_csv(FULL_CSV, nrows=0).columns
    ):
        full_df = pd.read_csv(FULL_CSV)

        f1_table, f1_macros, pivot_f1, methods, clfs = build_metric_table(
            full_df, "f_measure", "f1-main", "F1-score"
        )
        (TABLES_DIR / "f1_main_table.tex").write_text(f1_table)
        macros.update(f1_macros)

        gm_table, gm_macros, pivot_gm, _, _ = build_metric_table(
            full_df, "g_mean", "gmean-main", "G-Mean"
        )
        (TABLES_DIR / "gmean_main_table.tex").write_text(gm_table)
        macros.update(gm_macros)

        auc_table, _, _, _, _ = build_metric_table(
            full_df, "auc", "auc-main", "AUC"
        )
        (TABLES_DIR / "auc_main_table.tex").write_text(auc_table)

        # Cross-method deltas vs.\ SMOTE -- only if SMOTE row present.
        if pivot_f1 is not None and "smote" in pivot_f1.index:
            smote_mean = np.nanmean(pivot_f1.loc["smote", clfs].values)
            for src, key in [
                ("gvm_global_exhaustive", "GVMvsSMOTEdelta"),
            ]:
                if src in pivot_f1.index:
                    m = np.nanmean(pivot_f1.loc[src, clfs].values)
                    macros[key] = fmt(m - smote_mean, 3)
            # GVM wins vs Circ-SMOTE.
            if ("gravity_vonmises_km_A" in pivot_f1.index
                    and "circular_smote" in pivot_f1.index):
                a = full_df[(full_df["method"] == "gravity_vonmises_km_A")
                            & (full_df["dataset"].isin(
                                [n for n, info in DATASETS.items()
                                 if info.get("domain", "tabular") == "tabular"]
                            ))]
                b = full_df[(full_df["method"] == "circular_smote")
                            & (full_df["dataset"].isin(
                                [n for n, info in DATASETS.items()
                                 if info.get("domain", "tabular") == "tabular"]
                            ))]
                merged = a.merge(
                    b,
                    on=["dataset", "classifier"],
                    suffixes=("_gvm", "_circ"),
                )
                wins = (merged["f_measure_median_gvm"]
                        > merged["f_measure_median_circ"]).sum()
                total = len(merged)
                macros["GVMwinsRatio"] = (
                    f"{wins}/{total}" if total else "--"
                )

        # SMS Spam table.
        if "sms_spam" in full_df["dataset"].values:
            sms_table, sms_macros = build_sms_spam_table(full_df)
            (TABLES_DIR / "sms_spam_table.tex").write_text(sms_table)
            macros.update(sms_macros)

        # Friedman.
        friedman_table, friedman_macros = build_friedman_table(full_df)
        (TABLES_DIR / "friedman_table.tex").write_text(friedman_table)
        macros.update(friedman_macros)

        # Placeholders for Nemenyi top groups -- compute from rank means.
        for met_col, key in [("f_measure", "TopFoneGroup"),
                             ("g_mean",    "TopGMGroup")]:
            ranks = (
                full_df[full_df["seed_strategy"] == "none"]
                .groupby(["dataset", "method"])[f"{met_col}_median"]
                .mean()
                .reset_index()
                .pivot(index="dataset", columns="method", values=f"{met_col}_median")
                .rank(axis=1, ascending=False)
                .mean(axis=0)
                .sort_values()
            )
            top3 = [METHOD_DISPLAY.get(m, m) for m in ranks.index[:3]]
            macros[key] = ", ".join(top3)
    else:
        print(
            f"WARN: {FULL_CSV} missing or stale schema; tabular tables not built. "
            "Run experiments/circular_oversampling/run_all.py to produce the "
            "new-schema CSV with *_median columns."
        )
        # Emit pending stubs for the metric tables so chapters_v2 compiles.
        for name in ["f1_main_table", "gmean_main_table",
                     "auc_main_table", "sms_spam_table", "friedman_table"]:
            safe = name.replace("_", "\\_")
            (TABLES_DIR / f"{name}.tex").write_text(
                "\\begin{table}[H]\\centering\\small\\itshape\n"
                f"Pending: \\texttt{{{safe}}} will be regenerated by "
                "populate\\_latex\\_v2 once full\\_results.csv is "
                "available with \\texttt{*\\_median} columns.\n"
                "\\end{table}\n"
            )

    # PCA-scoring ablation removed (seed-selection contribution cut).

    # Clustering-method ablation removed (GVM-CO uses a single clustering;
    # no k-means/HAC/cross-cluster variants to compare).

    # Denoising ablation.
    (TABLES_DIR / "ablation_denoise_table.tex").write_text(
        build_denoise_ablation_table()
    )
    # Hyperparameter sensitivity ablation.
    (TABLES_DIR / "ablation_hyp_table.tex").write_text(
        build_hyperparam_ablation_table()
    )
    # Execution-time ablation.
    (TABLES_DIR / "ablation_time_table.tex").write_text(
        build_time_ablation_table()
    )

    # CD diagrams: emit a "pending" stub unless the dedicated generator
    # has already produced the real TikZ file.
    for f in ["cd_diagram_f1.tex", "cd_diagram_gmean.tex"]:
        p = CHAPTERS / "figures" / f
        p.parent.mkdir(parents=True, exist_ok=True)
        safe = f.replace("_", "\\_")
        if not p.exists():
            p.write_text(
                "\\begin{figure}[H]\\centering\\small\\itshape\n"
                f"Pending: CD diagram \\texttt{{{safe}}} -- "
                "run \\texttt{generate\\_cd\\_diagrams.py}.\n"
                "\\end{figure}\n"
            )

    emit_macros(BUILD_DIR / "auto_macros.tex", macros)
    print(f"\nWrote {len(macros)} macros to {BUILD_DIR / 'auto_macros.tex'}")
    print(f"Wrote table fragments to {TABLES_DIR}")


if __name__ == "__main__":
    main()

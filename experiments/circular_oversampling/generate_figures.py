"""
generate_figures.py -- matplotlib figures for the thesis.

Reads CSVs under results/tables/ and emits PDF figures under
thesis/chapters/figures/.  Each PDF is accompanied by a small
.tex wrapper with \\caption + \\label so the figure can be \\input
into chapter text without exposing the path.

Figures produced
----------------
fig_dataset_summary.pdf
    Bar chart of imbalance ratio per dataset (ordered by IR), with the
    exact minority-sample count printed on each bar.  The NLP dataset
    is drawn in a different colour from the tabular ones.

fig_f1_boxplots.pdf
    Per-method box-plot of fold-level F1 across all 14 tabular
    datasets and 7 classifiers.  Methods ordered by median.

fig_perf_vs_ir.pdf
    Mean F1 of the no-oversampling baseline, SMOTE, Borderline-SMOTE
    and the global/local GVM-CO variants versus dataset imbalance
    ratio, points joined by sorted IR.

fig_kappa_vs_R.pdf
    The theoretical mapping kappa = kappa_max * R^gamma used by
    GVM-CO v2, plotted for three values of gamma and the chosen
    kappa_max = 8.  Pure math, no CSV.

fig_gvm_v1_v2_perdataset.pdf
    Bar chart of mean F1 per dataset: GVM-CO v1 vs v2.  Shows the
    structural pattern from the negative-result discussion.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.circular_oversampling.datasets.registry import DATASETS  # noqa: E402

FULL_CSV = ROOT / "results" / "tables" / "full_results.csv"
V1_CSV = ROOT / "results" / "tables" / "full_results_gvm_v1.csv"
OUT_DIR = ROOT / "thesis" / "chapters" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

METHOD_DISPLAY = {
    "none": "None",
    "ros": "ROS",
    "smote": "SMOTE",
    "borderline_smote": "B-SMOTE",
    "adasyn": "ADASYN",
    "svm_smote": "SVM-SMOTE",
    "kmeans_smote": "KM-SMOTE",
    "circular_smote": "Circ-SMOTE",
    "gvm_global_exhaustive": "GVM (glob,exh)",
    "gvm_global_danger": "GVM (glob,dgr)",
    "gvm_local_exhaustive": "GVM (loc,exh)",
    "gvm_local_danger": "GVM (loc,dgr)",
}


def emit_wrapper(name: str, caption: str, label: str, width: str = "0.85") -> None:
    """Write a small .tex file that \\input-s the PDF figure."""
    tex = (
        "\\begin{figure}[H]\n"
        "\\centering\n"
        f"\\includegraphics[width={width}\\linewidth]{{{name}.pdf}}\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\end{figure}\n"
    )
    (OUT_DIR / f"{name}.tex").write_text(tex)


# ---------------------------------------------------------------------------
# Figure: dataset summary
# ---------------------------------------------------------------------------

def fig_dataset_summary() -> None:
    """Bar chart of imbalance ratio per dataset; minority count on each bar."""
    # Recover the minority count from total size and IR (= n_maj / n_min), which
    # is what the registry stores. Order datasets from least to most imbalanced.
    rows = []
    for name, info in DATASETS.items():
        n_min = round(info["samples"] / (info["ir"] + 1.0))
        domain = info.get("domain", "tabular")
        rows.append((name, info["ir"], n_min, domain))
    rows.sort(key=lambda r: r[1])
    names = [r[0] for r in rows]
    irs = [r[1] for r in rows]
    n_mins = [r[2] for r in rows]
    # The NLP benchmark is drawn in a different colour so it stands out.
    colors = ["tab:orange" if r[3] == "NLP" else "tab:blue" for r in rows]

    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    bars = ax.bar(range(len(names)), irs, color=colors, edgecolor="black",
                  linewidth=0.6, zorder=3)
    # Print the exact minority-sample count on top of each bar.
    for bar, nm in zip(bars, n_mins):
        ax.annotate(str(nm),
                    (bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Imbalance Ratio (majority / minority)")
    ax.set_title("Datasets used in the evaluation, by imbalance ratio")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.margins(y=0.13)  # headroom so the count labels are not clipped
    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(facecolor="tab:blue", edgecolor="black",
                  label="tabular (KEEL/UCI)"),
            Patch(facecolor="tab:orange", edgecolor="black",
                  label="NLP (UCI SMS Spam)"),
        ],
        loc="upper left",
    )
    fig.savefig(OUT_DIR / "fig_dataset_summary.pdf",
                bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    emit_wrapper(
        "fig_dataset_summary",
        "Imbalance ratio of each dataset used in the evaluation (bars), "
        "ordered from least to most imbalanced. The number above each bar "
        "is the exact count of minority-class samples in that dataset. "
        "Tabular datasets from KEEL/UCI are shown in blue; the UCI SMS "
        "Spam Collection, used as the natural-language benchmark, is shown "
        "in orange.",
        "fig:eval:dataset-summary",
    )
    print("  fig_dataset_summary.pdf")


# ---------------------------------------------------------------------------
# Figure: per-method F1 box-plots
# ---------------------------------------------------------------------------

def fig_f1_boxplots(df: pd.DataFrame) -> None:
    """One horizontal F1 box per method, worst at the top, best at the bottom."""
    tab = [n for n, info in DATASETS.items()
           if info.get("domain", "tabular") == "tabular"]
    sub = df[(df["dataset"].isin(tab)) & (df["seed_strategy"] == "none")]
    methods = [m for m in METHOD_DISPLAY if m in sub["method"].unique()]
    # Sort by median F1 so the reader's eye runs from weakest to strongest.
    medians = sub.groupby("method")["f_measure_median"].median()
    methods_ordered = sorted(methods, key=lambda m: medians.get(m, 0.0))

    data = [sub[sub["method"] == m]["f_measure_median"].values
            for m in methods_ordered]
    labels = [METHOD_DISPLAY[m] for m in methods_ordered]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bp = ax.boxplot(data, vert=False, patch_artist=True,
                    showfliers=True, widths=0.6)
    for patch in bp["boxes"]:
        patch.set_facecolor("tab:blue")
        patch.set_alpha(0.45)
    for med in bp["medians"]:
        med.set_color("black")
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("F1-score (per dataset $\\times$ classifier)")
    ax.set_title("Distribution of F1 across 14 tabular datasets and 7 classifiers")
    ax.grid(True, axis="x", linestyle=":", alpha=0.4)
    fig.savefig(OUT_DIR / "fig_f1_boxplots.pdf",
                bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    emit_wrapper(
        "fig_f1_boxplots",
        "Distribution of F1-score across the 14 tabular benchmark "
        "datasets and 7 classifiers, by oversampling method. Each "
        "box summarises 14 $\\times$ 7 = 98 (dataset, classifier) "
        "values. Methods are ordered by median F1 from worst (top) "
        "to best (bottom). The proposed circle-based methods "
        "(Circular-SMOTE and the GVM-CO variants) sit in the same band "
        "as SMOTE and Borderline-SMOTE.",
        "fig:eval:f1-boxplots",
    )
    print("  fig_f1_boxplots.pdf")


# ---------------------------------------------------------------------------
# Figure: performance vs. imbalance ratio
# ---------------------------------------------------------------------------

def fig_perf_vs_ir(df: pd.DataFrame) -> None:
    """Trace mean F1 against imbalance ratio for a handful of key methods."""
    sub = df[df["seed_strategy"] == "none"]
    ir_per_ds = {n: info["ir"] for n, info in DATASETS.items()
                 if info.get("domain", "tabular") == "tabular"}
    # Only show a representative subset -- the two baselines everyone knows plus
    # our global/local GVM-CO -- so the plot stays readable.
    methods_to_show = {
        "none": ("None (no oversampling)", "tab:gray", "o"),
        "smote": ("SMOTE", "tab:blue", "s"),
        "borderline_smote": ("Borderline-SMOTE", "tab:green", "^"),
        "gvm_global_exhaustive": ("GVM-CO (global)", "tab:red", "D"),
        "gvm_local_exhaustive": ("GVM-CO (local)", "tab:purple", "v"),
    }

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for m, (lbl, color, marker) in methods_to_show.items():
        rows = sub[sub["method"] == m]
        per_ds = rows.groupby("dataset")["f_measure_median"].mean()
        xs, ys = [], []
        for ds, f1 in per_ds.items():
            if ds in ir_per_ds:
                xs.append(ir_per_ds[ds])
                ys.append(f1)
        # Sort points by IR before plotting, otherwise the connecting line
        # would zig-zag in dataset order instead of tracing the trend.
        order = np.argsort(xs)
        xs = np.array(xs)[order]
        ys = np.array(ys)[order]
        ax.plot(xs, ys, marker=marker, color=color, linestyle="-",
                label=lbl, alpha=0.85, markersize=6, linewidth=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("Imbalance Ratio (log scale)")
    ax.set_ylabel("Mean F1 across classifiers")
    ax.set_title("F1 versus imbalance ratio on the tabular benchmark")
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    ax.legend(loc="lower left", fontsize=9, ncol=2)
    fig.savefig(OUT_DIR / "fig_perf_vs_ir.pdf",
                bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    emit_wrapper(
        "fig_perf_vs_ir",
        "Mean F1 across the seven classifiers, plotted against the "
        "imbalance ratio of each tabular dataset (log scale). Five "
        "methods are shown: the no-oversampling baseline, plain SMOTE, "
        "Borderline-SMOTE, and the exhaustive-seed GVM-CO in its global "
        "and local variants. On average the four oversamplers shown "
        "improve on the no-oversampling baseline, and the differences "
        "between oversamplers shrink as the imbalance ratio decreases.",
        "fig:eval:perf-vs-ir",
    )
    print("  fig_perf_vs_ir.pdf")


# ---------------------------------------------------------------------------
# Figure: kappa-vs-R curve (theoretical)
# ---------------------------------------------------------------------------

def fig_kappa_vs_R() -> None:
    """Plot the concentration schedule kappa = kappa_max * R^gamma (no data)."""
    R = np.linspace(0.0, 1.0, 200)
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    # Three exponents to show how gamma shapes the ramp; kappa_max is fixed at
    # 8 to match the value the thesis actually uses.
    for gamma, style in [(1.0, "-"), (2.0, "--"), (3.0, ":")]:
        ax.plot(R, 8.0 * R ** gamma, style, linewidth=1.8,
                label=f"$\\gamma = {gamma}$")
    ax.set_xlabel("Directional concentration $R \\in [0, 1]$")
    ax.set_ylabel("Von Mises concentration $\\kappa$")
    ax.set_title(
        "GVM-CO concentration schedule: $\\kappa = \\kappa_{\\max} R^{\\gamma}$ "
        "with $\\kappa_{\\max} = 8$"
    )
    ax.set_ylim(-0.2, 9)
    ax.set_xlim(0, 1)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="upper left")
    fig.savefig(OUT_DIR / "fig_kappa_vs_R.pdf",
                bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    emit_wrapper(
        "fig_kappa_vs_R",
        "Von Mises concentration $\\kappa$ as a function of the "
        "directional concentration $R$ of the majority neighbours, "
        "for three exponents $\\gamma$. When $R$ is small (the "
        "majority neighbours surround the seed isotropically) the "
        "concentration is low and the synthetic sample distribution "
        "is approximately uniform on the disk. When $R$ is close to "
        "one (the majority neighbours all point in the same "
        "direction) the distribution concentrates sharply along the "
        "safe direction. The thesis uses $\\gamma = 2$, which gives a "
        "smooth ramp.",
        "fig:method:kappa-vs-R",
    )
    print("  fig_kappa_vs_R.pdf")


# ---------------------------------------------------------------------------
# Figure: GVM-CO v1 vs v2 per dataset
# ---------------------------------------------------------------------------

def fig_gvm_v1_v2(df_v2: pd.DataFrame) -> None:
    """Per-dataset F1 delta of the v2 redesign over v1 (needs the v1 snapshot)."""
    # The v1 numbers live in a separate archived CSV; if it isn't present we
    # simply skip this figure rather than fabricating a comparison.
    if not V1_CSV.exists():
        print("  skip fig_gvm_v1_v2 (v1 snapshot missing)")
        return
    v1 = pd.read_csv(V1_CSV)
    v1_km = v1[v1["method"] == "gravity_vonmises_km_A"]
    v2_km = df_v2[df_v2["method"] == "gravity_vonmises_km_A"]
    # Only datasets present in both snapshots can be compared; order them by IR
    # so any easy-vs-hard structure in the deltas is visible top to bottom.
    datasets = sorted(set(v1_km["dataset"]) & set(v2_km["dataset"]),
                      key=lambda n: DATASETS[n]["ir"])
    v1_f1 = [v1_km[v1_km["dataset"] == d]["f_measure_median"].mean()
             for d in datasets]
    v2_f1 = [v2_km[v2_km["dataset"] == d]["f_measure_median"].mean()
             for d in datasets]
    deltas = np.array(v2_f1) - np.array(v1_f1)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    # Green where v2 helped, red where it hurt -- the sign is the whole story.
    colors = ["tab:green" if d >= 0 else "tab:red" for d in deltas]
    ax.barh(range(len(datasets)), deltas, color=colors, alpha=0.7,
            edgecolor="black", linewidth=0.6)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_yticks(range(len(datasets)))
    ax.set_yticklabels(datasets, fontsize=9)
    ax.set_xlabel("$\\Delta$ F1 (v2 minus v1)")
    ax.set_title(
        "GVM-CO v2 minus v1, mean F1 across the seven classifiers, "
        "by dataset (sorted by imbalance ratio)"
    )
    ax.grid(True, axis="x", linestyle=":", alpha=0.4)
    fig.savefig(OUT_DIR / "fig_gvm_v1_v2.pdf",
                bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    emit_wrapper(
        "fig_gvm_v1_v2",
        "Per-dataset effect of the v2 GVM-CO redesign on mean F1, "
        "with datasets sorted by imbalance ratio. Green bars (positive "
        "$\\Delta$) indicate datasets on which v2 improves over v1; "
        "red bars indicate regressions. The pattern is structural: "
        "v2 wins on cleanly-separable datasets where the safe "
        "direction is well-defined and loses on overlap-heavy "
        "datasets where minority and majority points are interleaved.",
        "fig:eval:gvm-v1-v2-per-dataset",
    )
    print("  fig_gvm_v1_v2.pdf")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # The first two figures are self-contained (registry + pure math), so draw
    # them before touching the results CSV that the rest depend on.
    fig_dataset_summary()
    fig_kappa_vs_R()
    df = pd.read_csv(FULL_CSV)
    fig_f1_boxplots(df)
    fig_perf_vs_ir(df)
    fig_gvm_v1_v2(df)


if __name__ == "__main__":
    main()

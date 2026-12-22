"""
generate_cd_diagrams.py -- Nemenyi critical-difference diagrams (matplotlib).

Reads results/tables/full_results.csv and emits, for each metric, a
critical-difference diagram as a PDF figure that the thesis includes
via \\includegraphics.  Compared with TikZ, matplotlib gives exact
control over the figure box size, font metrics, and label placement,
which keeps the method names inside the text area instead of being
clipped at the page margin.

Output
------
thesis/chapters/figures/cd_diagram_<metric>.pdf
thesis/chapters/figures/cd_diagram_<metric>.tex
    Tiny wrapper that the chapter \\input{}s; it emits a
    figure + \\includegraphics + \\caption + \\label so the file paths
    and captions stay co-located with the data they describe.

Run
---
    /opt/anaconda3/bin/python experiments/circular_oversampling/generate_cd_diagrams.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # noqa: E402
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.circular_oversampling.datasets.registry import DATASETS  # noqa: E402

FULL_CSV = ROOT / "results" / "tables" / "full_results.csv"
OUT_DIR = ROOT / "thesis" / "chapters" / "figures"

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

# Studentised range / sqrt(2) at alpha = 0.05, infinite df.
Q_ALPHA_005 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
    8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313,
    14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517,
    20: 3.544,
}


def average_ranks(df: pd.DataFrame, metric_col: str,
                  methods: list[str]) -> tuple[pd.Series, int]:
    """Mean rank of each method across the tabular datasets, plus the count N."""
    # Restrict to the plain (no seed-selection) rows on the tabular benchmark;
    # the CD analysis is defined over that single comparison set.
    sub = df[df["seed_strategy"] == "none"]
    tabular = [n for n, info in DATASETS.items()
               if info.get("domain", "tabular") == "tabular"]
    sub = sub[sub["dataset"].isin(tabular)]
    # Collapse the classifier axis first (mean per dataset x method), then rank
    # the methods within each dataset -- higher metric gets the better (lower) rank.
    agg = (sub.groupby(["dataset", "method"])[metric_col]
              .mean()
              .reset_index())
    wide = agg.pivot(index="dataset", columns="method",
                     values=metric_col)[methods].dropna()
    ranks = wide.rank(axis=1, ascending=False, method="average")
    # N is the number of datasets that survived the dropna (all methods present).
    return ranks.mean(axis=0), wide.shape[0]


def nemenyi_cd(k: int, N: int) -> float:
    """Critical distance for the Nemenyi post-hoc test (k methods, N datasets)."""
    q = Q_ALPHA_005[k]
    return q * np.sqrt(k * (k + 1) / (6.0 * N))


def maximal_groups(sorted_ranks: np.ndarray, cd: float) -> list[tuple[int, int]]:
    """Index spans of methods whose ranks are all within CD of each other.

    These become the horizontal "not significantly different" bars in the
    diagram. We first grow the widest run starting at each position, then drop
    any run that is fully contained in another so only the maximal bars remain.
    """
    n = len(sorted_ranks)
    raw = []
    i = 0
    while i < n:
        # Extend the group while the far end stays within the critical distance
        # of the anchor at i.
        j = i
        while j + 1 < n and sorted_ranks[j + 1] - sorted_ranks[i] < cd:
            j += 1
        if j > i:
            raw.append((i, j))
        i += 1
    # Keep only maximal spans: discard (a) if some other span (b) covers it.
    out = []
    for a in raw:
        if not any(b[0] <= a[0] and b[1] >= a[1] and b != a for b in raw):
            out.append(a)
    return out


def render(metric_col: str, label: str, caption: str,
           df: pd.DataFrame, methods: list[str]) -> Path:
    """Draw one CD diagram (PDF + .tex wrapper) for a single metric."""
    ranks, N = average_ranks(df, metric_col, methods)
    k = len(methods)
    sorted_order = ranks.sort_values()  # ascending -> best (lowest rank) first
    sorted_methods = sorted_order.index.tolist()
    sorted_vals = sorted_order.values
    cd = nemenyi_cd(k, N)
    groups = maximal_groups(sorted_vals, cd)

    # Layout: axis spans [lo, hi]; methods placed at their ranks; half labelled
    # above the axis (best k/2), half below (worst k/2).
    lo = float(np.floor(sorted_vals.min() - 0.3))
    hi = float(np.ceil(sorted_vals.max() + 0.3))
    # Guarantee a minimum axis span so a tight cluster of ranks still gets a
    # readable, uncramped horizontal scale.
    if hi - lo < 4:
        hi = lo + 4

    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    # Main axis line.
    ax.hlines(0, lo, hi, color="black", lw=1.2)
    # Tick marks and labels.
    for t in np.arange(np.ceil(lo), hi + 1e-9, 1.0):
        ax.vlines(t, -0.04, 0.04, color="black", lw=1.0)
        ax.text(t, 0.10, f"{int(t)}", ha="center", va="bottom", fontsize=9)

    # Distribute labels: best half on the LEFT side, worst half on RIGHT.
    n_top = (k + 1) // 2
    top_methods = sorted_methods[:n_top]          # lowest rank values -> labelled on left
    bottom_methods = sorted_methods[n_top:]       # highest rank values -> labelled on right

    label_anchor_left = lo - 0.05
    label_anchor_right = hi + 0.05

    for idx, m in enumerate(top_methods):
        r = ranks[m]
        y_drop = -0.18 - 0.13 * idx
        ax.vlines(r, 0, y_drop, color="gray", lw=0.7)
        ax.hlines(y_drop, label_anchor_left, r, color="gray", lw=0.7)
        ax.text(label_anchor_left - 0.04, y_drop,
                METHOD_DISPLAY.get(m, m),
                ha="right", va="center", fontsize=9)
    for idx, m in enumerate(bottom_methods):
        r = ranks[m]
        y_drop = -0.18 - 0.13 * idx
        ax.vlines(r, 0, y_drop, color="gray", lw=0.7)
        ax.hlines(y_drop, r, label_anchor_right, color="gray", lw=0.7)
        ax.text(label_anchor_right + 0.04, y_drop,
                METHOD_DISPLAY.get(m, m),
                ha="left", va="center", fontsize=9)

    # Non-significance groups: thick horizontal bars just above the axis.
    for gi, (a, b) in enumerate(groups):
        y_bar = 0.30 + 0.10 * gi
        ax.hlines(y_bar, sorted_vals[a] - 0.05, sorted_vals[b] + 0.05,
                  color="black", lw=3.0)

    # Critical-distance ruler in the top-right corner of the panel.
    cd_y = 0.65
    cd_left = lo + 0.2
    cd_right = cd_left + cd
    ax.hlines(cd_y, cd_left, cd_right, color="black", lw=2.0)
    ax.vlines(cd_left, cd_y - 0.06, cd_y + 0.06, color="black", lw=1.5)
    ax.vlines(cd_right, cd_y - 0.06, cd_y + 0.06, color="black", lw=1.5)
    ax.text((cd_left + cd_right) / 2, cd_y + 0.08,
            f"CD = {cd:.2f}", ha="center", va="bottom",
            fontsize=10, fontweight="bold")

    # Cosmetics.
    ax.set_xlim(lo - 2.6, hi + 2.6)
    ax.set_ylim(-0.18 - 0.13 * max(len(top_methods), len(bottom_methods)) - 0.2, 0.9)
    ax.set_axis_off()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / f"cd_diagram_{label}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    # Wrapper .tex.
    tex = (
        "\\begin{figure}[H]\n"
        "\\centering\n"
        f"\\includegraphics[width=0.95\\linewidth]{{cd_diagram_{label}.pdf}}\n"
        f"\\caption{{{caption} Average ranks over $N={N}$ datasets and "
        f"$k={k}$ methods. Horizontal bars connect groups of methods "
        f"whose mean ranks differ by less than the critical distance "
        f"$\\mathrm{{CD}} = {cd:.3f}$ at $\\alpha = 0.05$.}}\n"
        f"\\label{{fig:eval:cd:{label}}}\n"
        "\\end{figure}\n"
    )
    tex_path = OUT_DIR / f"cd_diagram_{label}.tex"
    tex_path.write_text(tex)
    print(f"  wrote {pdf_path.name} + {tex_path.name} "
          f"(k={k}, N={N}, CD={cd:.3f}, groups={len(groups)})")
    return pdf_path


def main():
    if not FULL_CSV.exists():
        raise FileNotFoundError(f"missing {FULL_CSV}")
    df = pd.read_csv(FULL_CSV)
    # Fail loudly on a stale CSV rather than silently plotting the wrong thing.
    if "f_measure_median" not in df.columns:
        raise RuntimeError("full_results.csv has old schema; re-run run_all.py")

    # Preserve the display order in METHOD_DISPLAY, but only keep methods that
    # actually appear in this run's results.
    methods = [m for m in METHOD_DISPLAY if m in df["method"].unique()]
    if len(methods) < 2:
        raise RuntimeError("not enough methods to plot CD diagrams")

    for metric, label, caption in [
        ("f_measure_median", "f1",
         "Critical-difference diagram on F1-score."),
        ("g_mean_median",    "gmean",
         "Critical-difference diagram on G-Mean."),
    ]:
        render(metric, label, caption, df, methods)


if __name__ == "__main__":
    main()

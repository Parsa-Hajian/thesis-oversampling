"""
Generate Figure 1.1 (fig:intro:metrics): a paper x metric grid showing which
evaluation metric each canonical SMOTE-family paper reports as its headline
result and which it co-reports, plus the metrics the three authoritative
surveys recommend.

This figure replaces the former Table 1.1 (tab:intro:metrics). The data are
hand-curated from the cited papers' main empirical tables and survey
recommendations; this script is the single source of truth for that mapping.

Output: thesis/chapters/figures/fig_intro_metrics.pdf  (vector, publication grade)

Colorblind-safe categorical palette (Okabe-Ito blue/orange) with redundant
text glyphs (H / o / R) so the figure is legible in grayscale.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

# ----------------------------------------------------------------------------
# Data.  Cell codes: 0 = not reported, 1 = co-reported, 2 = headline metric
# (papers), 3 = recommended by survey.
# ----------------------------------------------------------------------------
metrics = ["ROC-AUC", "F-measure", "G-mean", "Precision", "Recall",
           "Accuracy", "Bal. acc.", "PR-AUC", "MCC"]

papers = [
    ("SMOTE",            [2, 0, 0, 0, 0, 0, 0, 0, 0]),
    ("Borderline-SMOTE", [0, 2, 0, 1, 1, 0, 0, 0, 0]),
    ("ADASYN",           [0, 1, 2, 1, 1, 1, 0, 0, 0]),
    ("Safe-Level SMOTE", [1, 2, 0, 1, 1, 0, 0, 0, 0]),
    ("DBSMOTE",          [2, 2, 0, 1, 1, 0, 0, 0, 0]),
    ("K-Means SMOTE",    [1, 1, 2, 0, 0, 0, 0, 0, 0]),
    ("Geometric SMOTE",  [1, 1, 2, 0, 0, 0, 0, 0, 0]),
    ("Batista 2004",     [2, 0, 0, 0, 0, 0, 0, 0, 0]),
    ("SMOTE-IPF",        [2, 0, 0, 0, 0, 0, 0, 0, 0]),
    ("Galar 2012",       [2, 0, 0, 0, 0, 0, 0, 0, 0]),
]
surveys = [
    ("He & Garcia 2009", [3, 3, 3, 0, 0, 0, 0, 3, 0]),
    ("Fernandez 2018",   [3, 3, 3, 0, 0, 0, 0, 0, 0]),
    ("Branco 2016",      [3, 3, 3, 0, 0, 0, 3, 0, 3]),
]

# Stack the two groups into one matrix; the row index at which surveys begin
# (n_papers) is reused later to draw the separator and italicise those labels.
rows = papers + surveys
row_labels = [name for name, _ in rows]
M = np.array([vals for _, vals in rows])
n_rows, n_cols = M.shape
n_papers = len(papers)

# ----------------------------------------------------------------------------
# Style (publication, sans-serif).
# ----------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,   # editable/embeddable TrueType
    "ps.fonttype": 42,
})

# Okabe-Ito safe categorical colors.
c_none = "#f0f0f0"   # not reported
c_co   = "#9ecae1"   # co-reported (light blue)
c_head = "#08519c"   # headline (dark blue)
c_rec  = "#E69F00"   # recommended by survey (orange)
cmap = ListedColormap([c_none, c_co, c_head, c_rec])
# Boundaries sit on the half-integers so each integer code 0..3 maps cleanly
# to exactly one colour band.
norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

glyph = {1: "∘", 2: "H", 3: "R"}   # ring, H, R

fig, ax = plt.subplots(figsize=(6.6, 4.4))
ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")

# Overlay a text glyph on every non-empty cell. Colour alone is not enough:
# the glyph keeps the figure readable when printed in grayscale.
for i in range(n_rows):
    for j in range(n_cols):
        v = M[i, j]
        if v == 0:
            continue
        # Dark "headline" cells need white text for contrast; the rest are light.
        txt_color = "white" if v == 2 else "black"
        ax.text(j, i, glyph[v], ha="center", va="center",
                fontsize=7.5, color=txt_color, fontweight="bold")

# White minor gridlines offset by half a cell act as the separators between
# the imshow squares, giving the grid its "tiled" look.
ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
ax.grid(which="minor", color="white", linewidth=1.4)
ax.tick_params(which="minor", length=0)

# Axis labels.
ax.set_xticks(np.arange(n_cols))
ax.set_xticklabels(metrics, rotation=40, ha="right", fontsize=7.5)
ax.set_yticks(np.arange(n_rows))
ax.set_yticklabels(row_labels, fontsize=7.5)
for k, lbl in enumerate(ax.get_yticklabels()):
    if k >= n_papers:
        lbl.set_style("italic")   # italic sets the survey rows apart from methods

# Separator between papers and surveys.
sep = n_papers - 0.5
ax.axhline(sep, color="black", linewidth=1.0)
ax.text(n_cols - 0.4, (n_papers - 1) / 2.0, "Methods", rotation=270,
        va="center", ha="left", fontsize=7.5, color="0.35")
ax.text(n_cols - 0.4, (n_papers + n_rows - 1) / 2.0, "Surveys", rotation=270,
        va="center", ha="left", fontsize=7.5, color="0.35")

ax.set_xlim(-0.5, n_cols - 0.5 + 0.9)  # room for side labels
for s in ax.spines.values():
    s.set_visible(False)

# Legend.
handles = [
    Patch(facecolor=c_head, edgecolor="none", label="Headline metric (H)"),
    Patch(facecolor=c_co, edgecolor="none", label="Co-reported (∘)"),
    Patch(facecolor=c_rec, edgecolor="none", label="Recommended by survey (R)"),
]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.22),
          ncol=3, frameon=False, fontsize=7.2, handlelength=1.2,
          columnspacing=1.2, handletextpad=0.5)

fig.tight_layout()

# Climb from this script's location up to the shared thesis figures directory.
out_dir = os.path.join(os.path.dirname(__file__),
                       "..", "..", "thesis", "chapters", "figures")
out_dir = os.path.normpath(out_dir)
out_pdf = os.path.join(out_dir, "fig_intro_metrics.pdf")
fig.savefig(out_pdf, bbox_inches="tight")
print("wrote", out_pdf)

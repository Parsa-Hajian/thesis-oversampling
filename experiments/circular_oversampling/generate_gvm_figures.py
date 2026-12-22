"""Chapter 3 (GVM-CO) method figures, built from REAL data.

Every illustration is drawn from the minority class of the glass1 dataset,
projected to the 2-D PCA space GVM-CO actually works in, with the default
configuration (K = 3 clusters, p = 8, kappa_max = 8, gamma = 2). Captions with
the full setup live in the LaTeX chapter. Colourblind-safe (Okabe-Ito), vector
PDF. Run directly, or call main().
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.lines import Line2D
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from sklearn.decomposition import PCA

from src.circular_oversampling.datasets.loader import load_dataset
from src.circular_oversampling.preprocessing.projection import to_2d
from src.circular_oversampling.core.gvm_oversampler import _net_pull, GravityVonMises
from src.circular_oversampling.utils.geometry import vmf_in_ball

# All datasets, for the per-variant overview grids used in Chapter 4.
GRID_DATASETS = ['ecoli1', 'ecoli2', 'ecoli3', 'glass1', 'glass4', 'yeast1', 'yeast3',
                 'new-thyroid1', 'haberman', 'vehicle0', 'pima', 'wisconsin',
                 'heart', 'ionosphere', 'sms_spam']

OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "..", "..", "thesis", "chapters", "figures"))

# Okabe-Ito roles, shared with the rest of the thesis figures.
MIN = "#8c8c8c"; SEED = "#000000"; REF = "#009E73"
CONTR = "#E69F00"; RES = "#0072B2"; DISK = "#D55E00"

# The dataset and configuration every figure below is built on.
DATASET = "glass1"
K = 3          # minority clusters (reference points)
P = 8          # disk population / nearest neighbours
KAPPA_MAX, GAMMA = 8.0, 2.0

plt.rcParams.update({"font.family": "sans-serif", "font.size": 11,
                     "savefig.bbox": "tight", "figure.dpi": 150})


def _arrow(ax, p, q, c, lw=2.4, ms=16, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms,
                                 lw=lw, color=c, ls=ls, zorder=6))


def _finish(ax):
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])


def _build_scene():
    """Load glass1, project the minority class to 2-D, cluster it, and precompute
    everything the figures share (disk radii, reference masses, per-seed R)."""
    X, y = load_dataset(DATASET)
    pts, _ = to_2d(X[y == 1], random_state=42, use_pca=True)
    labels = KMeans(K, n_init=10, random_state=0).fit_predict(pts)
    centres = np.array([pts[labels == c].mean(0) for c in range(K)])
    masses = np.array([(labels == c).sum() for c in range(K)], float)
    nn = NearestNeighbors(n_neighbors=P + 1).fit(pts)
    dists, idx = nn.kneighbors(pts)
    radii = dists[:, P]

    def contributions(x):
        d = centres - x
        n = np.linalg.norm(d, axis=1)
        f = (masses / n ** 3)[:, None] * d
        return f, f.sum(0)

    Rvals = np.array([_net_pull(pts[i], centres, masses)[1] for i in range(len(pts))])

    # pick the seeds the figures highlight
    d2c = np.min(np.linalg.norm(pts[:, None, :] - centres[None, :, :], axis=2), axis=1)
    off = d2c > np.percentile(d2c, 40)          # not sitting on a centroid

    def pick(mask, target):
        c = np.where(mask & ~np.isnan(Rvals))[0]
        return int(c[np.argmin(np.abs(Rvals[c] - target))]) if len(c) else int(np.nanargmax(Rvals))

    central = int(np.argmin(np.linalg.norm(pts - pts.mean(0), axis=1)))
    direction_seed = pick(off & (Rvals > 0.6) & (Rvals < 0.85), 0.75)
    loR = int(np.nanargmin(Rvals))

    def _second_over_first(i):
        m = np.sort(np.linalg.norm(contributions(pts[i])[0], axis=1))[::-1]
        return m[1] / (m[0] + 1e-12)
    cand = np.where(off & (Rvals > 0.85))[0]
    hiR = int(cand[np.argmax([_second_over_first(i) for i in cand])]) if len(cand) else int(np.nanargmax(Rvals))
    dense, sparse = int(np.argmin(radii)), int(np.argmax(radii))

    return dict(pts=pts, labels=labels, centres=centres, masses=masses, idx=idx,
                radii=radii, contributions=contributions, Rvals=Rvals,
                central=central, direction_seed=direction_seed, hiR=hiR, loR=loR,
                dense=dense, sparse=sparse)


def _variant_grid(source, fname, title):
    """One 15-panel overview: original minority + the synthetic points a GVM-CO
    variant produces, per dataset, in each dataset's own 2-D PCA view."""
    fig, axes = plt.subplots(3, 5, figsize=(18, 10))
    for ax, name in zip(axes.ravel(), GRID_DATASETS):
        Xi, yi = load_dataset(name)
        Xr, yr = GravityVonMises(gravity_source=source, random_state=42).fit_resample(Xi, yi)
        syn = Xr[len(yi):]
        pca = PCA(2, random_state=0).fit(Xi)
        ax.scatter(*pca.transform(Xi[yi == 0]).T, s=5, c="#e5e5e5")
        ax.scatter(*pca.transform(Xi[yi == 1]).T, s=14, c=RES)
        ax.scatter(*pca.transform(syn).T, s=8, c=CONTR, alpha=.5)
        ax.set_title(f"{name} (+{len(syn)})", fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color="#e5e5e5", label='majority'),
                        Line2D([], [], marker='o', ls='', color=RES, label='original minority'),
                        Line2D([], [], marker='o', ls='', color=CONTR, label='GVM-CO synthetic')],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03), fontsize=13)
    fig.suptitle(title, y=1.06, fontsize=14)
    fig.tight_layout(); fig.savefig(f"{OUT}/{fname}.pdf", bbox_inches="tight"); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    S = _build_scene()
    pts, centres, masses = S["pts"], S["centres"], S["masses"]
    radii, idx = S["radii"], S["idx"]
    contributions = S["contributions"]
    span = pts.max(0) - pts.min(0)

    # --- disk ---
    fig, ax = plt.subplots(figsize=(6, 5)); c = S["central"]
    ax.scatter(*pts.T, s=22, c=MIN, alpha=.55)
    ax.scatter(*pts[idx[c, 1:P + 1]].T, s=55, c=REF, edgecolor="k", lw=.4, zorder=5)
    ax.scatter(*pts[c], s=240, marker="*", c=SEED, zorder=7)
    ax.add_patch(Circle(pts[c], radii[c], fill=False, ec=DISK, lw=2.2, ls="--"))
    _finish(ax); ax.set_title(f"Generation disk: the $p={P}$ nearest minority neighbours set $r_i$")
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color=MIN, label='minority points'),
                       Line2D([], [], marker='*', ls='', color=SEED, ms=12, label='seed $x_i$'),
                       Line2D([], [], marker='o', ls='', color=REF, label=f'$p={P}$ nearest neighbours'),
                       Line2D([], [], ls='--', color=DISK, label='disk $B(x_i,r_i)$')],
              loc="best", fontsize=9, framealpha=.9)
    fig.savefig(f"{OUT}/fig_gvm_disk.pdf"); plt.close(fig)

    # --- sources: global (centroids) vs local (in-disk points) ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8)); cols = ["#56B4E9", "#CC79A7", "#F0E442"]
    c0 = S["central"]
    axG = axes[0]
    for k in range(K):
        axG.scatter(*pts[S["labels"] == k].T, s=20, c=cols[k], alpha=.65)
    axG.scatter(*centres.T, s=90 + masses * 12, c=REF, edgecolor="k", lw=.8, zorder=6)
    for k in range(K):
        axG.annotate(f"$w={int(masses[k])}$", centres[k], textcoords="offset points",
                     xytext=(6, 6), fontsize=9, color="#0b5")
    axG.scatter(*pts[c0], s=210, marker="*", c=SEED, zorder=7)
    _finish(axG); axG.set_title("global: $K$ cluster centroids (weight $=$ size)")
    axL = axes[1]
    axL.scatter(*pts.T, s=18, c=MIN, alpha=.4)
    axL.add_patch(Circle(pts[c0], radii[c0], fill=False, ec=DISK, lw=2.0, ls="--"))
    axL.scatter(*pts[idx[c0, 1:P + 1]].T, s=70, c=REF, edgecolor="k", lw=.5, zorder=6)
    axL.scatter(*pts[c0], s=210, marker="*", c=SEED, zorder=7)
    _finish(axL); axL.set_title(f"local: the $p={P}$ in-disk points (unit weight)")
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color=REF, ms=10, label='reference points $c_m$'),
                        Line2D([], [], marker='*', ls='', color=SEED, ms=12, label='seed $x_i$'),
                        Line2D([], [], ls='--', color=DISK, label="seed's disk")],
               loc="lower center", ncol=3, fontsize=9, framealpha=.9, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("The two reference sets of GVM-CO", y=1.02)
    fig.savefig(f"{OUT}/fig_gvm_sources.pdf"); plt.close(fig)

    # --- direction ---
    fig, ax = plt.subplots(figsize=(6, 5)); x = pts[S["direction_seed"]]
    f, G = contributions(x); mu, R = _net_pull(x, centres, masses)
    sc = 0.45 * span.mean() / (np.linalg.norm(f, axis=1).max() + 1e-9)
    ax.scatter(*pts.T, s=16, c=MIN, alpha=.4)
    ax.scatter(*centres.T, s=90 + masses * 12, c=REF, edgecolor="k", lw=.8, zorder=6)
    for m in range(K):
        _arrow(ax, x, x + f[m] * sc, CONTR, lw=2.0, ms=13)
    _arrow(ax, x, x + G * sc, RES, lw=3.0, ms=20)
    ax.scatter(*x, s=240, marker="*", c=SEED, zorder=7)
    _finish(ax); ax.set_title(f"Direction of the bias: $\\mu_i=G/\\|G\\|$   (here $R_i={R:.2f}$)")
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color=REF, ms=11, label='reference $c_m$'),
                       Line2D([], [], color=CONTR, lw=2.4, label='contribution $f_m$'),
                       Line2D([], [], color=RES, lw=3, label='resultant $G(x_i)$ / aim $\\mu_i$'),
                       Line2D([], [], marker='*', ls='', color=SEED, ms=12, label='seed $x_i$')],
              loc="best", fontsize=9, framealpha=.9)
    fig.savefig(f"{OUT}/fig_gvm_direction.pdf"); plt.close(fig)

    # --- dominance ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, si, tag in zip(axes, [S["hiR"], S["loR"]], ["high agreement", "low agreement"]):
        x = pts[si]; f, G = contributions(x); mu, R = _net_pull(x, centres, masses)
        sc = 0.45 * span.mean() / (np.linalg.norm(f, axis=1).max() + 1e-9)
        ax.scatter(*pts.T, s=14, c=MIN, alpha=.35)
        ax.scatter(*centres.T, s=80 + masses * 10, c=REF, edgecolor="k", lw=.7, zorder=6)
        for m in range(K):
            _arrow(ax, x, x + f[m] * sc, CONTR, lw=1.8, ms=12)
        _arrow(ax, x, x + G * sc, RES, lw=3.0, ms=18)
        ax.scatter(*x, s=210, marker="*", c=SEED, zorder=7)
        _finish(ax); ax.set_title(f"{tag}:  $R_i={R:.2f}$")
    fig.legend(handles=[Line2D([], [], color=CONTR, lw=2.4, label='contributions $f_m$'),
                        Line2D([], [], color=RES, lw=3, label='resultant $G$'),
                        Line2D([], [], marker='*', ls='', color=SEED, ms=12, label='seed $x_i$')],
               loc="lower center", ncol=3, fontsize=9, framealpha=.9, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Pull dominance $R_i=\\|\\sum_m f_m\\|/\\sum_m\\|f_m\\|$: aligned pulls reinforce, conflicting ones cancel", y=1.02)
    fig.savefig(f"{OUT}/fig_gvm_dominance.pdf"); plt.close(fig)

    # --- concentration ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8)); rng = np.random.default_rng(0)
    for ax, si, tag in zip(axes, [S["hiR"], S["loR"]], ["high $R$", "low $R$"]):
        x = pts[si]; mu, R = _net_pull(x, centres, masses); kap = KAPPA_MAX * R ** GAMMA
        draws = vmf_in_ball(rng, x, radii[si], mu, kap, 250)
        ax.scatter(*pts.T, s=12, c=MIN, alpha=.3)
        ax.add_patch(Circle(x, radii[si], fill=False, ec=DISK, lw=1.5, ls="--"))
        ax.scatter(*draws.T, s=12, c=CONTR, alpha=.5, zorder=4)
        _arrow(ax, x, x + mu * radii[si], RES, lw=2.6, ms=16)
        ax.scatter(*x, s=210, marker="*", c=SEED, zorder=7)
        _finish(ax); ax.set_title(f"{tag}: $\\kappa_i=8R^2={kap:.2f}$")
    axes[0].legend(handles=[Line2D([], [], marker='o', ls='', color=CONTR, label='synthetic draws'),
                            Line2D([], [], color=RES, lw=2.6, label='aim $\\mu_i$'),
                            Line2D([], [], ls='--', color=DISK, label='disk')],
                   loc="best", fontsize=9, framealpha=.9)
    fig.suptitle("Concentration $\\kappa_i=\\kappa_{\\max}R_i^{\\gamma}$: more agreement $\\Rightarrow$ tighter cone", y=1.02)
    fig.savefig(f"{OUT}/fig_gvm_concentration.pdf"); plt.close(fig)

    # --- radius: naive r~U (centre-heavy) vs r=r_i U^{1/d} (area-uniform), inside a real disk ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8)); rng = np.random.default_rng(0)
    c0 = S["central"]; seed_pt = pts[c0]; R_i = radii[c0]; d, N = 2, 300
    ang = rng.uniform(0, 2 * np.pi, N); U = rng.uniform(0, 1, N)
    naive = seed_pt + (R_i * U)[:, None] * np.c_[np.cos(ang), np.sin(ang)]
    correct = seed_pt + (R_i * U ** (1 / d))[:, None] * np.c_[np.cos(ang), np.sin(ang)]
    for ax, draws, tag in zip(axes, [naive, correct],
                              ["naive $r=r_i\\,U$ (bunches at centre)",
                               "used $r=r_i\\,U^{1/d}$ (even over area)"]):
        ax.add_patch(Circle(seed_pt, R_i, fill=False, ec=DISK, lw=2.0, ls="--"))
        ax.scatter(*draws.T, s=14, c=CONTR, alpha=.55)
        ax.scatter(*seed_pt, s=210, marker="*", c=SEED, zorder=7)
        _finish(ax); ax.set_title(tag)
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color=CONTR, label='synthetic draws'),
                        Line2D([], [], marker='*', ls='', color=SEED, ms=12, label='seed $x_i$'),
                        Line2D([], [], ls='--', color=DISK, label='disk $B(x_i,r_i)$')],
               loc="lower center", ncol=3, fontsize=9, framealpha=.9, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Volume-uniform radial sampling inside a real disk ($d=2$)", y=1.02)
    fig.savefig(f"{OUT}/fig_gvm_radius.pdf"); plt.close(fig)

    # --- mixture (future work) ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8)); rng = np.random.default_rng(1)
    si = S["loR"]; x = pts[si]; f, G = contributions(x); mu, R = _net_pull(x, centres, masses)
    kap = KAPPA_MAX * R ** GAMMA
    axL = axes[0]
    dL = vmf_in_ball(rng, x, radii[si], mu, kap, 250)
    axL.scatter(*pts.T, s=12, c=MIN, alpha=.3)
    axL.scatter(*centres.T, s=80 + masses * 10, c=REF, edgecolor="k", lw=.7, zorder=6)
    axL.scatter(*dL.T, s=12, c=CONTR, alpha=.5); _arrow(axL, x, x + mu * radii[si], RES, lw=2.6, ms=16)
    axL.scatter(*x, s=210, marker="*", c=SEED, zorder=7); _finish(axL)
    axL.set_title("single resultant $\\mu_i$ (current)")
    axR = axes[1]
    strengths = np.linalg.norm(f, axis=1); w = strengths / strengths.sum()
    comp = rng.choice(K, size=250, p=w); parts = []
    for m in range(K):
        dm = (centres[m] - x); dm = dm / (np.linalg.norm(dm) + 1e-9); nm = int((comp == m).sum())
        if nm:
            parts.append(vmf_in_ball(rng, x, radii[si], dm, 6.0, nm))
    dR = np.vstack(parts)
    axR.scatter(*pts.T, s=12, c=MIN, alpha=.3)
    axR.scatter(*centres.T, s=80 + masses * 10, c=REF, edgecolor="k", lw=.7, zorder=6)
    axR.scatter(*dR.T, s=12, c="#009E73", alpha=.5)
    for m in range(K):
        dm = (centres[m] - x) / (np.linalg.norm(centres[m] - x) + 1e-9)
        _arrow(axR, x, x + dm * radii[si] * w[m] * K, "#009E73", lw=2.0, ms=13)
    axR.scatter(*x, s=210, marker="*", c=SEED, zorder=7); _finish(axR)
    axR.set_title("mixture toward each $c_m$ (future work)")
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color=REF, ms=10, label='reference $c_m$'),
                        Line2D([], [], marker='o', ls='', color=CONTR, label='single-resultant draws'),
                        Line2D([], [], marker='o', ls='', color='#009E73', label='mixture draws'),
                        Line2D([], [], color=RES, lw=2.6, label='aim')],
               loc="lower center", ncol=4, fontsize=9, framealpha=.9, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Single resultant vs mixture generation for a multimodal neighbourhood ($R_i$ low)", y=1.02)
    fig.savefig(f"{OUT}/fig_gvm_mixture.pdf"); plt.close(fig)

    # --- Chapter 4 overview grids, one per variant ---
    _variant_grid("global", "fig_gvm_grid_global",
                  "GVM-CO (global variant): synthetic points across all datasets (2-D PCA)")
    _variant_grid("local", "fig_gvm_grid_local",
                  "GVM-CO (local variant): synthetic points across all datasets (2-D PCA)")

    print("wrote GVM-CO figures (real data:", DATASET + ") to", OUT)


if __name__ == "__main__":
    main()

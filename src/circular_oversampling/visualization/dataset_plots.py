"""
Quick-look plots for inspecting the class distribution of a dataset.

These are exploratory helpers used while getting to know the benchmarks -- one
scatter for a single dataset and a grid for eyeballing many at once. Anything
higher than two dimensions is squashed to a PCA plane just for the picture.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def plot_dataset_2d(X, y, title="", figsize=(6, 5)):
    """
    Scatter a dataset in 2D, projecting through PCA when it has more than
    two features. Points are coloured by class with the class size in the
    legend, which makes the imbalance visible at a glance.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    # Anything beyond 2D can't be drawn directly, so collapse to two PCs.
    if X.shape[1] > 2:
        pca = PCA(n_components=2, random_state=42)
        X2 = pca.fit_transform(X)
        xlabel, ylabel = "PC1", "PC2"
    else:
        X2 = X
        xlabel, ylabel = "Feature 1", "Feature 2"

    fig, ax = plt.subplots(figsize=figsize)
    classes = np.unique(y)
    # Two-colour cycle (blue majority, orange minority); index wraps with %
    # so it never errors even if a dataset somehow has more than two classes.
    colors = ["#1f77b4", "#ff7f0e"]

    for i, c in enumerate(classes):
        mask = y == c
        n_c = mask.sum()
        ax.scatter(X2[mask, 0], X2[mask, 1], c=colors[i % len(colors)],
                  s=15, alpha=0.6, label=f"Class {c} (n={n_c})")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    return fig


def plot_dataset_summary_grid(datasets, ncols=4, figsize=(16, 12)):
    """
    Tile many datasets as small 2D scatter panels, one per dataset, each
    titled with its imbalance ratio and size. Handy as a single overview
    figure when comparing the whole benchmark suite.

    Parameters
    ----------
    datasets : dict of {name: (X, y)}
    """
    # Enough rows to fit every dataset given the requested column count.
    n = len(datasets)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    # atleast_2d so single-row grids can still be indexed as axes[row, col].
    axes = np.atleast_2d(axes)

    for idx, (name, (X, y)) in enumerate(datasets.items()):
        row, col = divmod(idx, ncols)
        ax = axes[row, col]

        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y)

        if X_arr.shape[1] > 2:
            pca = PCA(n_components=2, random_state=42)
            X2 = pca.fit_transform(X_arr)
        else:
            X2 = X_arr

        classes = np.unique(y_arr)
        colors = ["#1f77b4", "#ff7f0e"]

        for i, c in enumerate(classes):
            mask = y_arr == c
            ax.scatter(X2[mask, 0], X2[mask, 1], c=colors[i % len(colors)],
                      s=8, alpha=0.5)

        # Put the key facts (imbalance ratio, sample count) in the panel title;
        # guard the division so an all-one-class panel can't blow up.
        n_min = min(np.bincount(y_arr.astype(int)))
        n_maj = max(np.bincount(y_arr.astype(int)))
        ir = n_maj / max(n_min, 1)
        ax.set_title(f"{name}\nIR={ir:.1f}, n={len(y_arr)}", fontsize=9)
        # Ticks add clutter at this size and carry no meaning post-PCA.
        ax.set_xticks([])
        ax.set_yticks([])

    # The last row is usually only partly filled; blank out the leftover cells.
    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row, col].set_visible(False)

    plt.suptitle("Dataset Overview", fontsize=14, y=1.02)
    plt.tight_layout()
    return fig

"""
One clustering call for picking minority-class seeds.

The circular oversampler grows synthetic points around a handful of seed
locations rather than around every minority sample, and those seeds are just
cluster centres. This module hides the choice of algorithm behind a single
``cluster_minority`` call: ask for K-Means or HAC, get back labels and centres
in the same format either way, so the rest of the pipeline doesn't care which
was used.
"""

import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering


def _compute_centers(X, labels):
    """Centre of each cluster = mean of its assigned points.

    K-Means hands us centres for free, but HAC doesn't, so we derive them here.
    Sorting the unique labels keeps the row order of the returned centres
    stable and aligned with sorted label values.
    """
    unique_labels = np.sort(np.unique(labels))
    centers = np.empty((len(unique_labels), X.shape[1]), dtype=np.float64)
    for i, lab in enumerate(unique_labels):
        centers[i] = X[labels == lab].mean(axis=0)
    return centers


def cluster_minority(X, method="kmeans", n_clusters=3, random_state=42):
    """Cluster the minority samples and return ``(labels, centers)``.

    ``X`` should be the minority class only. ``method`` picks the algorithm:
    ``"kmeans"`` (fast, seed-dependent) or ``"hac"`` (Ward-linkage
    agglomerative, deterministic). Either way you get one label per sample and
    a centre per cluster; K-Means gives its own centres, HAC's are recomputed
    as cluster means so both paths return the same thing. Unknown methods raise
    ``ValueError``.
    """
    X = np.asarray(X, dtype=np.float64)
    method = method.lower().strip()

    # Can't ask for more clusters than there are points -- on a tiny minority
    # class the requested count may exceed the sample count, so cap it.
    n_clusters = min(n_clusters, X.shape[0])

    if method == "kmeans":
        model = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init="auto",  # let sklearn pick the run count (its new default)
        )
        model.fit(X)
        return model.labels_, model.cluster_centers_

    if method == "hac":
        # Ward keeps clusters compact, which suits seeds meant to sit in dense
        # regions of the minority class.
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage="ward",
        )
        labels = model.fit_predict(X)
        centers = _compute_centers(X, labels)
        return labels, centers

    raise ValueError(
        f"Unknown clustering method '{method}'. "
        f"Supported values: 'kmeans', 'hac'."
    )

"""
The three scoring metrics behind seed selection: JSD, AGTP, and Z.

Together they answer "does this seed set still look like the original minority
class?" from three angles:

- JSD  : Jensen-Shannon divergence between the per-dimension marginal
         histograms. Lower is better; 0 means the marginals match exactly.
- AGTP : the mean of a geometric term (do the mean and covariance line up?)
         and a topological term (do the kNN-distance distributions overlap?).
         Higher is better, bounded in [0, 1].
- Z    : how evenly the seeds are spread, measured as the coefficient of
         variation of their nearest-neighbour distances. Lower is better.

The selector combines them as AGTP - w1*JSD - w2*Z, so AGTP is the reward and
JSD/Z are penalties.
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors

EPS = 1e-12


def jensen_shannon_divergence(X_original, X_seeds, n_bins=30):
    """
    Mean Jensen-Shannon divergence between the two sets' marginal histograms.

    We treat each feature independently -- comparing full joint distributions
    would need far more samples than a seed set has -- and average the
    per-dimension divergences. Lower is better (0 = identical marginals).

    Parameters
    ----------
    X_original : ndarray, shape (n, d)
    X_seeds : ndarray, shape (m, d)
    n_bins : int

    Returns
    -------
    js : float
        Average JS divergence across dimensions.
    """
    X_original = np.asarray(X_original, dtype=float)
    X_seeds = np.asarray(X_seeds, dtype=float)
    d = X_original.shape[1]

    js_vals = np.zeros(d)
    for dim in range(d):
        vals_orig = X_original[:, dim]
        vals_seed = X_seeds[:, dim]

        # Bin both sets over their shared range so the histograms are aligned.
        lo = min(vals_orig.min(), vals_seed.min())
        hi = max(vals_orig.max(), vals_seed.max())
        # A constant feature has zero divergence and would break the binning.
        if hi - lo < EPS:
            js_vals[dim] = 0.0
            continue

        edges = np.linspace(lo, hi, n_bins + 1)
        bin_width = edges[1] - edges[0]

        h_orig, _ = np.histogram(vals_orig, bins=edges, density=True)
        h_seed, _ = np.histogram(vals_seed, bins=edges, density=True)

        # Convert densities back to probability mass, and add EPS so empty
        # bins don't produce log(0) below.
        p = h_orig * bin_width + EPS
        q = h_seed * bin_width + EPS

        # Renormalise after the EPS nudge.
        p = p / p.sum()
        q = q / q.sum()

        # JS = mean of the two KL divergences to the pointwise average m.
        m = 0.5 * (p + q)
        js_vals[dim] = 0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))

    return float(np.mean(js_vals))


def geometric_similarity(X_original, X_seeds):
    """
    How closely the seeds reproduce the first two moments of the full set.

    We compare the means (Euclidean distance) and the covariance matrices
    (Frobenius distance), normalise each by the magnitude of the original so
    the score is scale-free, and average the two.

    Parameters
    ----------
    X_original : ndarray, shape (n, d)
    X_seeds : ndarray, shape (m, d)

    Returns
    -------
    sim : float
        Similarity in [0, 1]. 1 = identical mean and covariance.
    """
    mean_orig = np.mean(X_original, axis=0)
    mean_seed = np.mean(X_seeds, axis=0)

    # Mean match: 1 when the centroids coincide, decaying as they drift apart.
    mean_dist = np.linalg.norm(mean_orig - mean_seed)
    scale = np.linalg.norm(mean_orig) + EPS
    mean_sim = max(0.0, 1.0 - mean_dist / scale)

    # Covariance match. Needs at least two points on each side to estimate a
    # covariance at all; otherwise treat the shapes as incomparable (sim 0).
    if X_original.shape[0] > 1 and X_seeds.shape[0] > 1:
        cov_orig = np.cov(X_original.T)
        cov_seed = np.cov(X_seeds.T)
        # 1-D data makes np.cov return a scalar; wrap it back into a matrix.
        if cov_orig.ndim == 0:
            cov_orig = np.array([[cov_orig]])
            cov_seed = np.array([[cov_seed]])
        cov_dist = np.linalg.norm(cov_orig - cov_seed, "fro")
        cov_scale = np.linalg.norm(cov_orig, "fro") + EPS
        cov_sim = max(0.0, 1.0 - cov_dist / cov_scale)
    else:
        cov_sim = 0.0

    return 0.5 * (mean_sim + cov_sim)


def topological_similarity(X_original, X_seeds, k=5):
    """
    How similar the local density of the seed set is to the original.

    We summarise local density by the distribution of each point's distances
    to its k nearest neighbours, then measure how much the two distributions
    overlap. Matching density means the seeds haven't collapsed together or
    spread out relative to the class they came from.

    Parameters
    ----------
    X_original : ndarray, shape (n, d)
    X_seeds : ndarray, shape (m, d)
    k : int
        Number of nearest neighbors.

    Returns
    -------
    sim : float
        Similarity in [0, 1]. 1 = identical kNN distance distributions.
    """
    n_orig = X_original.shape[0]
    n_seed = X_seeds.shape[0]

    # +1 because each point is its own nearest neighbour (distance 0), which
    # we discard below. Cap at the set size so we never ask for too many.
    k_orig = min(k + 1, n_orig)
    k_seed = min(k + 1, n_seed)

    # Too few points to have any real neighbours.
    if k_orig <= 1 or k_seed <= 1:
        return 0.0

    # Collect all kNN distances, dropping column 0 (the self-distance).
    nn_orig = NearestNeighbors(n_neighbors=k_orig).fit(X_original)
    d_orig, _ = nn_orig.kneighbors(X_original)
    knn_dists_orig = d_orig[:, 1:].flatten()

    nn_seed = NearestNeighbors(n_neighbors=k_seed).fit(X_seeds)
    d_seed, _ = nn_seed.kneighbors(X_seeds)
    knn_dists_seed = d_seed[:, 1:].flatten()

    # Overlap two histograms of those distances over their shared range.
    lo = min(knn_dists_orig.min(), knn_dists_seed.min())
    hi = max(knn_dists_orig.max(), knn_dists_seed.max())
    # All distances equal (e.g. degenerate data) -> the two distributions
    # are trivially identical.
    if hi - lo < EPS:
        return 1.0

    n_bins = 30
    edges = np.linspace(lo, hi, n_bins + 1)
    bin_width = edges[1] - edges[0]

    h_orig, _ = np.histogram(knn_dists_orig, bins=edges, density=True)
    h_seed, _ = np.histogram(knn_dists_seed, bins=edges, density=True)

    p_orig = h_orig * bin_width
    p_seed = h_seed * bin_width

    # Histogram-intersection: the shared area under both curves, in [0, 1].
    return float(np.sum(np.minimum(p_orig, p_seed)))


def agtp_score(X_original, X_seeds, k=5):
    """
    AGTP: the average of the geometric and topological similarity terms.

    Equal-weight combination of the two views -- moments and local density --
    into the single reward the selector maximises.

    Parameters
    ----------
    X_original : ndarray, shape (n, d)
    X_seeds : ndarray, shape (m, d)
    k : int
        k for topological similarity.

    Returns
    -------
    agtp : float
        Score in [0, 1]. Higher is better.
    """
    geo = geometric_similarity(X_original, X_seeds)
    topo = topological_similarity(X_original, X_seeds, k=k)
    return 0.5 * (geo + topo)


def smoothness_score(X_seeds):
    """
    Z: how regular the spacing between seeds is.

    We take each seed's distance to its nearest other seed and report the
    coefficient of variation (std / mean) of those distances. A low value
    means the seeds are spread out evenly; a high value means they clump in
    places and leave gaps elsewhere. Lower is better.

    Parameters
    ----------
    X_seeds : ndarray, shape (m, d)

    Returns
    -------
    z : float
        Smoothness score. Lower is better (more regular spacing).
    """
    m = X_seeds.shape[0]
    # A single seed has no spacing to speak of.
    if m <= 1:
        return 0.0

    # k=2 so the second column is the nearest *other* seed (column 0 is self).
    k = min(2, m)
    nn = NearestNeighbors(n_neighbors=k).fit(X_seeds)
    d, _ = nn.kneighbors(X_seeds)
    nn_dists = d[:, 1] if d.shape[1] > 1 else d[:, 0]

    mean_d = np.mean(nn_dists)
    std_d = np.std(nn_dists)

    # All seeds coincident -> no meaningful variation, call it perfectly smooth.
    if mean_d < EPS:
        return 0.0

    # Coefficient of variation: dimensionless, so it doesn't depend on scale.
    return float(std_d / mean_d)

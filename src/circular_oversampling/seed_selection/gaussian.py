"""
The simple random / Gaussian seed-selection baseline.

This is the naive comparison point for the geometry-aware selector: just pick
seeds at random from the minority class, optionally biasing the draw toward
the class centre with a Gaussian kernel. No scoring, no cleverness.
"""

import numpy as np


class GaussianSeedSelector:
    """
    Baseline seed selector: uniform random, or centre-weighted random.

    Parameters
    ----------
    method : str
        "random" for a plain uniform draw, "gaussian" to weight points near
        the minority centroid more heavily.
    random_state : int
        Random seed.
    """

    def __init__(self, method="random", random_state=42):
        self.method = method
        self.random_state = random_state

    def select(self, X_minority, n_seeds):
        """
        Draw ``n_seeds`` seeds from the minority class.

        Kept signature-compatible with :class:`SeedSelector` so the two can be
        swapped freely in experiments -- hence the score and log slots in the
        return value, even though this baseline doesn't compute them.

        Parameters
        ----------
        X_minority : ndarray, shape (n, d)
        n_seeds : int

        Returns
        -------
        seed_indices : ndarray, shape (n_seeds,)
        score : float
            Always 0.0 for this baseline.
        scores_log : dict
            Always empty for this baseline.
        """
        X = np.asarray(X_minority, dtype=float)
        n = X.shape[0]
        rng = np.random.default_rng(self.random_state)

        # Asked for everything (or more) -- just return all the points.
        if n_seeds >= n:
            return np.arange(n), 0.0, {}

        if self.method == "gaussian":
            # Bias the draw toward the centroid: a point's weight falls off as
            # a Gaussian of its distance to the mean.
            center = X.mean(axis=0)
            dists = np.linalg.norm(X - center, axis=1)
            # Use the median distance as the kernel width so the bias scales
            # with the spread of this particular minority class.
            sigma = np.median(dists) + 1e-12
            weights = np.exp(-0.5 * (dists / sigma) ** 2)
            weights = weights / weights.sum()
            indices = rng.choice(n, size=n_seeds, replace=False, p=weights)
        else:
            # Plain uniform draw, every point equally likely.
            indices = rng.choice(n, size=n_seeds, replace=False)

        return indices, 0.0, {}

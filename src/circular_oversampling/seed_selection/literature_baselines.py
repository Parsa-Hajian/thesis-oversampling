"""
Literature baselines for seed selection.

These are well-established geometry/density-aware sample selection
strategies that we compare against the proposed AGTP-JSD-Z selector.

Implemented baselines
---------------------
- KMeansPlusPlusSeedSelector
    Probabilistic seeding rule from
    Arthur D., Vassilvitskii S. (2007). "k-means++: the advantages of careful
    seeding." Proceedings of the 18th annual ACM-SIAM symposium on Discrete
    algorithms (SODA '07), 1027-1035.
    Each new seed is drawn with probability proportional to its squared
    distance to the nearest already-chosen seed. The result is a well-spread,
    density-biased seed set.

- FarthestFirstSeedSelector
    Greedy maxmin / farthest-first traversal from
    Gonzalez T. F. (1985). "Clustering to minimize the maximum intercluster
    distance." Theoretical Computer Science, 38, 293-306.
    The first seed is chosen at random; each subsequent seed maximizes the
    minimum distance to the already-chosen set. This is the deterministic
    coverage-maximizing analogue of k-means++.

Both selectors expose the same API as :class:`SeedSelector`:
    indices, score, scores_log = selector.select(X_minority, n_seeds)
Crucially, they report the *same* composite score
(AGTP - jsd_weight * JSD - z_weight * Z) as the proposed selector. They don't
optimise for it -- they pick seeds by their own rule and we score the result
afterwards -- but reporting it on the same scale keeps the comparison honest.
"""

import numpy as np
from sklearn.decomposition import PCA

from src.circular_oversampling.seed_selection.seed_quality_metrics import (
    agtp_score,
    jensen_shannon_divergence,
    smoothness_score,
)


def _score_seed_set(X_pca, idx, k_topo, jsd_weight, z_weight):
    """Score an already-chosen seed set with the proposed selector's objective.

    Shared by both baselines so they're all judged on identical terms.
    """
    X_seeds_pca = X_pca[idx]
    agtp = agtp_score(X_pca, X_seeds_pca, k=k_topo)
    jsd = jensen_shannon_divergence(X_pca, X_seeds_pca)
    z = smoothness_score(X_seeds_pca)
    score = agtp - jsd_weight * jsd - z_weight * z
    return score, {"agtp": agtp, "jsd": jsd, "z": z}


def _project(X, n_pcs, random_state):
    """PCA-project X for scoring only -- the seeds themselves are always chosen
    in the original feature space.

    Skips the projection when it wouldn't reduce dimensionality.
    """
    n, d = X.shape
    n_pcs = min(n_pcs, d, n)
    if n_pcs < d:
        return PCA(n_components=n_pcs, random_state=random_state).fit_transform(X)
    return X.copy()


class KMeansPlusPlusSeedSelector:
    """k-means++ probabilistic seeding (Arthur & Vassilvitskii, 2007).

    Parameters
    ----------
    n_pcs : int
        PCA components used only when scoring the chosen seed set.
    k_topo : int
        k for the topological component of AGTP.
    jsd_weight, z_weight : float
        Penalty weights, kept consistent with the proposed selector.
    random_state : int
    """

    def __init__(
        self,
        n_pcs=2,
        k_topo=5,
        jsd_weight=0.3,
        z_weight=0.5,
        random_state=42,
    ):
        self.n_pcs = n_pcs
        self.k_topo = k_topo
        self.jsd_weight = jsd_weight
        self.z_weight = z_weight
        self.random_state = random_state

    def select(self, X_minority, n_seeds):
        X = np.asarray(X_minority, dtype=float)
        n = X.shape[0]
        if n_seeds >= n:
            # Nothing to select -- take the whole class.
            return (
                np.arange(n),
                0.0,
                {"agtp": 1.0, "jsd": 0.0, "z": 0.0},
            )

        rng = np.random.default_rng(self.random_state)

        # Seed 0 is uniform random; d2[i] tracks the squared distance from
        # point i to the nearest seed chosen so far.
        first = int(rng.integers(n))
        chosen = [first]
        d2 = np.sum((X - X[first]) ** 2, axis=1)

        for _ in range(1, n_seeds):
            total = d2.sum()
            if total <= 0:
                # Every remaining point already coincides with a seed (e.g.
                # duplicates), so D^2 weighting is undefined -- pick uniformly.
                remaining = np.setdiff1d(np.arange(n), np.asarray(chosen))
                pick = int(rng.choice(remaining))
            else:
                # k-means++ rule: probability proportional to D^2. Resample on
                # the rare chance we land on an already-chosen point.
                probs = d2 / total
                pick = int(rng.choice(n, p=probs))
                while pick in chosen:
                    pick = int(rng.choice(n, p=probs))
            chosen.append(pick)
            # Update the nearest-seed distances with the new pick.
            new_d2 = np.sum((X - X[pick]) ** 2, axis=1)
            d2 = np.minimum(d2, new_d2)

        idx = np.array(chosen, dtype=int)
        X_pca = _project(X, self.n_pcs, self.random_state)
        score, log = _score_seed_set(
            X_pca, idx, self.k_topo, self.jsd_weight, self.z_weight
        )
        return idx, score, log


class FarthestFirstSeedSelector:
    """Greedy farthest-first / maxmin traversal (Gonzalez, 1985).

    The first seed is chosen at random; each subsequent seed maximises the
    minimum distance to the already-chosen set. Deterministic given the
    initial pick (controlled by ``random_state``).
    """

    def __init__(
        self,
        n_pcs=2,
        k_topo=5,
        jsd_weight=0.3,
        z_weight=0.5,
        random_state=42,
    ):
        self.n_pcs = n_pcs
        self.k_topo = k_topo
        self.jsd_weight = jsd_weight
        self.z_weight = z_weight
        self.random_state = random_state

    def select(self, X_minority, n_seeds):
        X = np.asarray(X_minority, dtype=float)
        n = X.shape[0]
        if n_seeds >= n:
            # Nothing to select -- take the whole class.
            return (
                np.arange(n),
                0.0,
                {"agtp": 1.0, "jsd": 0.0, "z": 0.0},
            )

        rng = np.random.default_rng(self.random_state)

        # First seed random; min_dist[i] is the distance from point i to the
        # closest seed picked so far.
        first = int(rng.integers(n))
        chosen = [first]
        min_dist = np.linalg.norm(X - X[first], axis=1)

        for _ in range(1, n_seeds):
            # maxmin: the next seed is whichever point is currently farthest
            # from the chosen set.
            pick = int(np.argmax(min_dist))
            chosen.append(pick)
            new_dist = np.linalg.norm(X - X[pick], axis=1)
            min_dist = np.minimum(min_dist, new_dist)
            # -inf so an already-chosen point can never win the argmax again.
            min_dist[pick] = -np.inf

        idx = np.array(chosen, dtype=int)
        X_pca = _project(X, self.n_pcs, self.random_state)
        score, log = _score_seed_set(
            X_pca, idx, self.k_topo, self.jsd_weight, self.z_weight
        )
        return idx, score, log

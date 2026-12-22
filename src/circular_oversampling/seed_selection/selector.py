"""
Geometry-preserving seed selection for oversampling.

Before we synthesise new minority points we first have to decide *which*
existing minority samples to grow from -- the "seeds". This module picks a seed
set that keeps the geometry of the minority class intact: good spatial
coverage, marginals close to the originals, and reasonably even spacing.

Rather than optimise anything clever, we sample-and-score. The pipeline is:
    1. Cluster the minority class with K-Means.
    2. Project to a low-dimensional PCA space used only for scoring.
    3. Draw N random candidate seed sets, stratified so each cluster is
       represented in proportion to its size.
    4. Score every candidate with  AGTP - jsd_weight * JSD - z_weight * Z
       (we want AGTP high, JSD and Z low).
    5. Keep the best-scoring candidate.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from src.circular_oversampling.seed_selection.seed_quality_metrics import (
    jensen_shannon_divergence,
    agtp_score,
    smoothness_score,
)


class SeedSelector:
    """
    The proposed geometry-preserving seed selector.

    The three penalty/reward terms pull in complementary directions: AGTP
    rewards matching the original shape, JSD punishes drifting marginals, and
    Z punishes clumpy, uneven spacing. Their weights are the main knobs.

    Parameters
    ----------
    n_candidates : int
        How many random candidate seed sets to draw and score.
    n_pcs : int
        Number of PCA components used when scoring candidates.
    k_clusters : int
        Number of K-Means clusters for the stratified sampling.
    k_topo : int
        k for the topological term of AGTP.
    jsd_weight : float
        Weight on the JSD penalty. score = AGTP - jsd_weight * JSD - z_weight * Z.
    z_weight : float
        Weight on the smoothness (Z) penalty.
    random_state : int
        Seed, so the whole selection is reproducible.
    """

    def __init__(
        self,
        n_candidates=100,
        n_pcs=2,
        k_clusters=5,
        k_topo=5,
        jsd_weight=0.3,
        z_weight=0.5,
        random_state=42,
    ):
        self.n_candidates = n_candidates
        self.n_pcs = n_pcs
        self.k_clusters = k_clusters
        self.k_topo = k_topo
        self.jsd_weight = jsd_weight
        self.z_weight = z_weight
        self.random_state = random_state

    def select(self, X_minority, n_seeds):
        """
        Choose the best ``n_seeds`` seeds out of the minority class.

        Returns
        -------
        seed_indices : ndarray, shape (n_seeds,)
            Row indices into ``X_minority``.
        best_score : float
            Composite score of the winning candidate.
        scores_log : dict with keys "agtp", "jsd", "z".
            The three components behind ``best_score``, for logging/analysis.
        """
        X = np.asarray(X_minority, dtype=float)
        n, d = X.shape

        # If we're asked for at least as many seeds as we have points, there's
        # nothing to choose -- just return everything and call it a perfect match.
        if n_seeds >= n:
            return np.arange(n), 0.0, {"agtp": 1.0, "jsd": 0.0, "z": 0.0}

        rng = np.random.default_rng(self.random_state)

        # Score in PCA space. We only bother projecting if it actually reduces
        # dimensionality; otherwise scoring on the raw features is equivalent.
        n_pcs = min(self.n_pcs, d, n)
        if n_pcs < d:
            pca = PCA(n_components=n_pcs, random_state=self.random_state)
            X_pca = pca.fit_transform(X)
        else:
            X_pca = X.copy()

        # Cluster the minority class so we can spread seeds across all regions
        # rather than letting the random draw over-represent dense areas.
        k = min(self.k_clusters, n)
        km = KMeans(n_clusters=k, n_init=10, random_state=self.random_state).fit(X_pca)
        labels = km.labels_

        # Allocate seeds to clusters proportionally to cluster size.
        cluster_sizes = np.bincount(labels, minlength=k)
        cluster_fracs = cluster_sizes / cluster_sizes.sum()
        seeds_per_cluster = np.round(cluster_fracs * n_seeds).astype(int)

        # Rounding rarely lands on exactly n_seeds; dump the leftover (which may
        # be negative) onto the largest cluster as a first correction.
        diff = n_seeds - seeds_per_cluster.sum()
        seeds_per_cluster[np.argmax(cluster_sizes)] += diff

        # A cluster can't yield more seeds than it has points. Clamp each quota,
        # then redistribute whatever shortfall that created to clusters that
        # still have spare points, largest first.
        for c in range(k):
            seeds_per_cluster[c] = min(seeds_per_cluster[c], cluster_sizes[c])
        remaining = n_seeds - seeds_per_cluster.sum()
        for c in np.argsort(-cluster_sizes):
            if remaining <= 0:
                break
            can_add = cluster_sizes[c] - seeds_per_cluster[c]
            add = min(remaining, can_add)
            seeds_per_cluster[c] += add
            remaining -= add

        best_score = -np.inf
        best_indices = None
        best_log = None

        # Random-search loop: build a stratified candidate, score it, keep the
        # best one seen so far.
        for _ in range(self.n_candidates):
            candidate = []
            for c in range(k):
                # Draw this cluster's quota without replacement from its members.
                cluster_idx = np.where(labels == c)[0]
                n_pick = int(seeds_per_cluster[c])
                if n_pick > 0 and len(cluster_idx) > 0:
                    picked = rng.choice(cluster_idx, size=n_pick, replace=False)
                    candidate.extend(picked.tolist())

            candidate = np.array(candidate)
            if len(candidate) == 0:
                continue

            X_seeds_pca = X_pca[candidate]

            # The three quality terms, combined into one score to maximise.
            jsd = jensen_shannon_divergence(X_pca, X_seeds_pca)
            agtp = agtp_score(X_pca, X_seeds_pca, k=self.k_topo)
            z = smoothness_score(X_seeds_pca)

            score = agtp - self.jsd_weight * jsd - self.z_weight * z

            if score > best_score:
                best_score = score
                best_indices = candidate
                best_log = {"agtp": agtp, "jsd": jsd, "z": z}

        # Safety net: if every candidate came out empty (pathological quotas),
        # fall back to a plain random draw so we always return something valid.
        if best_indices is None:
            best_indices = rng.choice(n, size=n_seeds, replace=False)
            best_log = {"agtp": 0.0, "jsd": 0.0, "z": 0.0}

        return best_indices, best_score, best_log

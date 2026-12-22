"""
GVM-CO: the gravity-biased Von Mises circular oversampler.

The idea behind this method is to treat the minority class as a little
"solar system". Every minority seed x_i sits inside a small disk, and instead
of throwing synthetic points around that disk uniformly (or along a straight
SMOTE segment), we let the rest of the minority mass *pull* the new points in
the direction where the class is actually concentrated. The majority class is
ignored completely -- all the geometry comes from the minority points alone.

Concretely, for each seed x_i we:

  1. Build a disk around x_i whose radius r_i reaches its p-th nearest
     minority neighbour, so the disk always contains exactly p of them.
     Dense neighbourhoods give small disks, sparse ones give large disks.

  2. Add up an inverse-square "gravity" from a handful of reference masses
     {(c_m, mass_m)}:

         f_m   = mass_m * (c_m - x_i) / ||c_m - x_i||^3      # one pull
         G     = sum_m f_m                                   # net pull
         mu    = G / ||G||                                   # aim direction
         R     = ||G|| / sum_m ||f_m||   in [0, 1]           # how much they agree
         kappa = kappa_max * R^gamma                         # aim tightness

     When one mass dominates, the pulls line up, R -> 1, and the bias is
     sharp. When the seed is tugged several ways at once they cancel, R -> 0,
     and generation falls back to roughly uniform over the disk.

  3. Draw the synthetic points inside the disk with a Von Mises-Fisher
     direction (mu, kappa) and a volume-uniform radius (r = r_i * U^(1/d)).

There are two flavours, differing only in where the reference masses come from:

  * "global"  -> the K minority cluster centroids, weighted by cluster size.
  * "local"   -> the p minority points already inside the disk, unit weight.

Finally, seeds don't all get the same number of synthetic points: denser
minority pockets (larger p / r_i^d) get proportionally more, so we reinforce
the structure that's already there instead of smearing points into the voids.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.neighbors import NearestNeighbors

from src.circular_oversampling.core.base_oversampler import BaseOversampler
from src.circular_oversampling.preprocessing.projection import from_2d, to_2d
from src.circular_oversampling.utils.geometry import vmf_in_ball
from src.circular_oversampling.utils.helpers import EPS


# --------------------------------------------------------------------------- #
# Small internal helpers                                                       #
# --------------------------------------------------------------------------- #

def _choose_cluster_count(n_min: int, K_max: int = 5) -> int:
    """Pick how many clusters to split the minority class into.

    Rule of thumb: grow K like sqrt(n/5) but never fewer than 2 and never more
    than K_max. Very small minorities (fewer than 4 points) aren't worth
    clustering at all, so they collapse to a single group.
    """
    if n_min < 4:
        return 1
    return int(min(K_max, max(2, int(np.sqrt(n_min / 5.0)))))


def _distribute_counts(weights: np.ndarray, n_total: int, rng) -> np.ndarray:
    """Hand out n_total synthetic points across the seeds.

    This is the classic largest-remainder (Hamilton) apportionment: give each
    seed its ideal share, floor it, then spend whatever points are left over on
    the seeds with the biggest fractional remainders. If every weight is zero
    (or there are no seeds) we just spread the points as evenly as we can.
    """
    n = len(weights)
    if n == 0 or n_total == 0:
        return np.zeros(n, dtype=int)

    total_weight = weights.sum()
    if total_weight <= 0:
        # No signal to go on -- split evenly, break the remainder ties at random.
        base = n_total // n
        out = np.full(n, base, dtype=int)
        leftover = n_total - base * n
        if leftover > 0:
            out[rng.choice(n, size=leftover, replace=False)] += 1
        return out

    ideal = weights / total_weight * n_total
    out = np.floor(ideal).astype(int)
    leftover = int(n_total - out.sum())
    if leftover > 0:
        # Whoever was rounded down the hardest gets the spare points first.
        order = np.argsort(-(ideal - out))
        for i in range(leftover):
            out[order[i % n]] += 1
    return out


def _net_pull(x_i: np.ndarray, centres: np.ndarray, masses: np.ndarray):
    """Sum up the inverse-square pulls felt at x_i.

    Returns the aim direction ``mu`` (unit length) and the agreement score
    ``R`` in [0, 1]. Any mass sitting essentially on top of x_i is dropped so
    we never divide by (almost) zero; if nothing is left, or the pulls cancel
    out exactly, we report ``(None, 0.0)`` and let the caller fall back to an
    isotropic draw.
    """
    offsets = centres - x_i                      # vector from the seed to each mass
    dist = np.linalg.norm(offsets, axis=1)
    usable = dist > EPS
    if not np.any(usable):
        return None, 0.0
    offsets, dist, masses = offsets[usable], dist[usable], masses[usable]

    # f_m = mass * (c_m - x_i) / ||.||^3  -- direction times inverse-square magnitude.
    pulls = (masses / dist ** 3)[:, None] * offsets
    net = pulls.sum(axis=0)

    net_norm = np.linalg.norm(net)
    total_norm = np.linalg.norm(pulls, axis=1).sum()
    if net_norm < EPS or total_norm < EPS:
        return None, 0.0
    return net / net_norm, float(net_norm / total_norm)


def _borderline_seeds(X_min, X_maj, k):
    """Flag the minority points that sit on the class border (SMOTE's DANGER set).

    A point counts as "in danger" when a majority of its k nearest neighbours
    (looking across *both* classes) belong to the majority class, but not all
    of them -- i.e. the majority fraction lands strictly between 1/2 and 1.
    Those are the points worth reinforcing; interior points and pure noise are
    left out. Returns a boolean mask over the minority rows.
    """
    n = len(X_min)
    if len(X_maj) == 0:
        return np.ones(n, dtype=bool)

    everything = np.vstack([X_min, X_maj])
    is_minority = np.concatenate([np.ones(n), np.zeros(len(X_maj))])
    k_eff = min(k + 1, len(everything))          # +1 because the first hit is the point itself
    nn = NearestNeighbors(n_neighbors=k_eff).fit(everything)
    _, idx = nn.kneighbors(X_min)

    majority_fraction = 1.0 - is_minority[idx[:, 1:]].mean(axis=1)
    return (majority_fraction > 0.5) & (majority_fraction < 1.0)


# --------------------------------------------------------------------------- #
# The oversampler                                                              #
# --------------------------------------------------------------------------- #

class GravityVonMises(BaseOversampler):
    """Minority-gravity Von Mises circular oversampler (GVM-CO).

    Parameters
    ----------
    sampling_strategy : float or int, default=1.0
    p : int, default=8
        Disk population: r_i reaches the seed's p-th nearest minority
        neighbour, and (in the local variant) those p in-disk points act as
        the gravity masses.
    gravity_source : {"global", "local"}, default="global"
        Where the pull comes from. "global" uses the K cluster centroids
        (weighted by size); "local" uses the p points inside the disk.
    K : int or None, default=None
        Cluster count for the global field; None means pick it automatically.
    kappa_max : float, default=8.0
        Tightest the aim cone can get (reached only at perfect agreement).
    gamma : float, default=2.0
        How steeply agreement R maps onto the concentration kappa.
    beta : float, default=0.5
        Allocation temperature. beta=1 follows local density exactly (and
        starves sparse regions); beta -> 0 approaches a flat, uniform split.
    cluster_method : {"kmeans", "hac"}, default="kmeans"
    denoise_method : {"tomek", "enn", None}, default=None
    minority_label, random_state, use_pca : see BaseOversampler.

    Notes
    -----
    A couple of legacy keyword arguments from the old majority-aware design are
    still accepted and quietly ignored, so old config files keep working.
    """

    def __init__(
        self,
        sampling_strategy=1.0,
        p=8,
        gravity_source="global",
        K=None,
        kappa_max=8.0,
        gamma=2.0,
        beta=0.5,
        seed_rule="exhaustive",
        k_danger=10,
        cluster_method="kmeans",
        clustering_method=None,        # older name for cluster_method
        denoise_method=None,
        minority_label=None,
        random_state=42,
        use_pca=True,
        **deprecated,                  # absorb retired majority-era knobs
    ):
        super().__init__(
            sampling_strategy=sampling_strategy,
            minority_label=minority_label,
            random_state=random_state,
            use_pca=use_pca,
        )
        self.p = p
        self.gravity_source = gravity_source
        self.K = K
        self.kappa_max = kappa_max
        self.gamma = gamma
        self.beta = beta
        self.seed_rule = seed_rule
        self.k_danger = k_danger
        # Accept either spelling; the newer "cluster_method" wins if both are given.
        self.cluster_method = clustering_method or cluster_method
        self.denoise_method = denoise_method
        self._deprecated = deprecated

    # ------------------------------------------------------------------ #
    def fit_resample(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)

        min_lab = self._get_minority_label(y)
        n_synth = self._get_n_synth(y, min_lab)
        if n_synth == 0:                         # already balanced -> nothing to do
            return X.copy(), y.copy()

        X_min_orig = X[y == min_lab]
        n_min = len(X_min_orig)
        if n_min < 2:                            # can't do geometry with a single point
            return X.copy(), y.copy()

        # All the geometry happens in a 2-D PCA view of the minority class
        # (or the raw feature space when use_pca=False). We lift the synthetic
        # points back to the original space at the very end.
        X_min, pca_model = to_2d(
            X_min_orig, random_state=self.random_state or 0, use_pca=self.use_pca
        )
        dim = X_min.shape[1]

        # Disk radius per seed = distance to its p-th nearest minority neighbour.
        # We ask for p+1 neighbours because the first one returned is the seed
        # itself (distance 0), which we skip.
        p_eff = int(min(self.p, n_min - 1))
        nn = NearestNeighbors(n_neighbors=p_eff + 1).fit(X_min)
        dists, idx = nn.kneighbors(X_min)
        radii = np.maximum(dists[:, p_eff], EPS)     # guard against a zero radius
        neighbour_idx = idx[:, 1:p_eff + 1]          # the p in-disk neighbours

        # For the global field, precompute the cluster centroids and their sizes
        # once; every seed then feels the pull of the same K masses.
        if self.gravity_source == "global":
            K_eff = self.K if self.K is not None else _choose_cluster_count(n_min)
            K_eff = max(1, min(K_eff, n_min))
            labels = self._cluster(X_min, K_eff, rng)
            centres, masses = [], []
            for c in range(K_eff):
                members = X_min[labels == c]
                if len(members):
                    centres.append(members.mean(axis=0))
                    masses.append(float(len(members)))
            centres = np.asarray(centres)
            masses = np.asarray(masses)

        # Work out the aim (mu) and the tightness (kappa) for each seed.
        mu = np.zeros((n_min, dim))
        kappa = np.zeros(n_min)
        for i in range(n_min):
            if self.gravity_source == "local":
                aim, agreement = _net_pull(
                    X_min[i], X_min[neighbour_idx[i]], np.ones(len(neighbour_idx[i]))
                )
            else:
                aim, agreement = _net_pull(X_min[i], centres, masses)

            if aim is None:
                # Pulls cancelled (or none survived): no preferred direction, so
                # aim at a random unit vector and let kappa=0 spread uniformly.
                mu[i] = rng.standard_normal(dim)
                mu[i] /= np.linalg.norm(mu[i]) + EPS
                kappa[i] = 0.0
            else:
                mu[i] = aim
                kappa[i] = max(self.kappa_max * (agreement ** self.gamma), 0.0)

        # Decide which seeds are allowed to spawn points. "danger" restricts
        # generation to borderline seeds; anything else lets every seed play.
        if self.seed_rule == "danger":
            seed_ok = _borderline_seeds(X_min_orig, X[y != min_lab], self.k_danger)
            if not seed_ok.any():
                seed_ok = np.ones(n_min, dtype=bool)   # nobody qualified -> don't stall, use all
        else:
            seed_ok = np.ones(n_min, dtype=bool)

        # Budget the synthetic points by local density (~ 1 / r^d), tempered by
        # beta, and zero out any seed that isn't allowed to generate.
        density = (1.0 / (radii ** dim)) ** self.beta
        weights = density * seed_ok
        per_seed = _distribute_counts(weights, n_synth, rng)

        # Draw the points, seed by seed, straight into a preallocated buffer.
        synth = np.empty((int(per_seed.sum()), dim))
        pos = 0
        for i in range(n_min):
            n_i = int(per_seed[i])
            if n_i == 0:
                continue
            synth[pos:pos + n_i] = vmf_in_ball(rng, X_min[i], radii[i], mu[i], kappa[i], n_i)
            pos += n_i

        # Back to the original feature space, then stitch onto the real data.
        X_synth = from_2d(synth, pca_model)
        X_res = np.vstack([X, X_synth])
        y_res = np.concatenate([y, np.full(len(X_synth), min_lab)])

        # Optional post-hoc cleaning (Tomek links / edited nearest neighbours).
        if self.denoise_method is not None:
            from src.circular_oversampling.preprocessing.denoising import denoise
            X_res, y_res = denoise(X_res, y_res, method=self.denoise_method)
        return X_res, y_res

    # ------------------------------------------------------------------ #
    def _cluster(self, X, K, rng):
        """Cluster the minority points; a single cluster short-circuits to all-zeros."""
        if K < 2:
            return np.zeros(len(X), dtype=int)
        if self.cluster_method == "hac":
            return AgglomerativeClustering(n_clusters=K).fit_predict(X)
        # Re-seed k-means from our own RNG so runs stay reproducible.
        seed = int(rng.integers(0, 2 ** 31))
        return KMeans(n_clusters=K, random_state=seed, n_init=10).fit_predict(X)

    def get_params(self):
        params = super().get_params()
        params.update({
            "p": self.p, "gravity_source": self.gravity_source, "K": self.K,
            "kappa_max": self.kappa_max, "gamma": self.gamma, "beta": self.beta,
            "seed_rule": self.seed_rule, "k_danger": self.k_danger,
            "cluster_method": self.cluster_method,
            "denoise_method": self.denoise_method,
        })
        return params

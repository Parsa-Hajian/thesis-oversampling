"""
Circular-SMOTE: the "control" oversampler for this study.

It's deliberately the plain version of the idea -- a disk with uniform
in-disk sampling -- so it can act as a baseline against the fancier,
gravity-biased variants elsewhere in the package. Here the disk is treated in
isolation, with no directional pull.

The recipe for each synthetic point is short:
    1. grab a random minority sample as the seed,
    2. pick one of its k nearest minority neighbours,
    3. draw the circle whose centre is their midpoint and whose radius is
       half the distance between them,
    4. drop a point somewhere uniformly inside that disk.

Dimensionality is handled two ways. By default (``use_pca=True``) we squeeze
the minority cloud into a 2-D PCA subspace, do the circle work there, and push
the results back out to full dimensionality afterwards. Turn PCA off and the
"circle" is really a d-dimensional hyperball, sampled with the general d-D ball
formula.

Points are produced in chunks rather than all at once, purely so peak memory
stays reasonable when the requested count is large.
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors

from src.circular_oversampling.core.base_oversampler import BaseOversampler
from src.circular_oversampling.preprocessing.projection import to_2d, from_2d
from src.circular_oversampling.utils.geometry import circle_from_pair, uniform_in_disk_vec, uniform_in_ball_batch


class CircularSMOTE(BaseOversampler):
    """Baseline Circular-SMOTE oversampler.

    Parameters
    ----------
    sampling_strategy : float or int, default=1.0
        Balance ratio (float) or a raw synthetic-sample count (int).
    k : int, default=5
        How many nearest minority neighbours a seed may pair with.
    minority_label : int, str, or None, default=None
        Minority label; left to inference when ``None``.
    random_state : int or None, default=42
        Seed for reproducibility.
    use_pca : bool, default=True
        ``True`` runs the geometry in a 2-D PCA subspace; ``False`` keeps it in
        the original d-dimensional space.
    chunk_size : int, default=20000
        Cap on how many points are generated in a single batch -- the lever
        that keeps memory in check for big oversampling jobs.
    """

    def __init__(self, sampling_strategy=1.0, k=5, minority_label=None,
                 random_state=42, use_pca=True, chunk_size=20000):
        super().__init__(
            sampling_strategy=sampling_strategy,
            minority_label=minority_label,
            random_state=random_state,
            use_pca=use_pca,
        )
        self.k = k
        self.chunk_size = chunk_size

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_resample(self, X, y):
        """Balance (X, y) by minting new minority points with Circular-SMOTE.

        Returns the originals stacked together with the freshly generated
        synthetic minority samples.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)

        min_lab = self._get_minority_label(y)
        n_synth = self._get_n_synth(y, min_lab)
        # Nothing to do if the strategy already considers the data balanced.
        if n_synth == 0:
            return X.copy(), y.copy()

        X_min = X[y == min_lab]
        n_min = len(X_min)

        # Move into whichever space we'll do the geometry in: the 2-D PCA
        # subspace by default, or the original d-D space if PCA is off. The
        # pca_model is kept so we can invert the projection later.
        X_min_2d, pca_model = to_2d(
            X_min, random_state=self.random_state or 0, use_pca=self.use_pca
        )

        # We can never ask for more neighbours than there are other minority
        # points, hence the clamp.
        k_eff = min(self.k, n_min - 1)
        if k_eff < 1:
            # Edge case: a single minority point leaves no neighbour to pair
            # with. There's no meaningful circle to draw, so we just clone that
            # lone point and add a whisper of noise to avoid exact duplicates.
            synth_2d = np.tile(X_min_2d[0], (n_synth, 1))
            synth_2d += rng.normal(0, 1e-6, synth_2d.shape)
            X_synth = from_2d(synth_2d, pca_model)
            return (
                np.vstack([X, X_synth]),
                np.concatenate([y, np.full(n_synth, min_lab)]),
            )

        # Precompute each minority point's neighbourhood once, up front, so the
        # per-batch loop only has to do cheap index lookups.
        nn = NearestNeighbors(n_neighbors=k_eff + 1, algorithm="auto")
        nn.fit(X_min_2d)
        # kneighbors returns k_eff+1 columns; column 0 is the point itself
        # (distance ~0), which we skip when picking a partner later on.
        _, nn_indices = nn.kneighbors(X_min_2d)

        # Build up the synthetic points a batch at a time so we never hold more
        # than chunk_size of them in memory simultaneously.
        synth_chunks = []
        remaining = n_synth

        while remaining > 0:
            batch = min(remaining, self.chunk_size)
            synth_chunks.append(
                self._generate_batch(X_min_2d, nn_indices, batch, k_eff, rng)
            )
            remaining -= batch

        synth_2d = np.vstack(synth_chunks)

        # Project the synthetic points back to the original feature space.
        X_synth = from_2d(synth_2d, pca_model)

        X_resampled = np.vstack([X, X_synth])
        y_resampled = np.concatenate([y, np.full(n_synth, min_lab)])
        return X_resampled, y_resampled

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _generate_batch(X_min_2d, nn_indices, batch_size, k_eff, rng):
        """Produce one batch of synthetic points, all in the working space.

        This is just the four-step recipe from the module docstring, but
        vectorised: instead of looping we draw ``batch_size`` anchors and
        partners at once and let NumPy build every circle in one shot.
        """
        n_min = len(X_min_2d)
        d = X_min_2d.shape[1]

        # One random seed ("anchor") per synthetic point.
        anchor_idx = rng.integers(0, n_min, size=batch_size)
        # And one random neighbour per anchor. Column 0 of nn_indices is the
        # point itself, so we sample from columns 1..k_eff to get a genuine
        # neighbour rather than the seed paired with itself.
        neigh_col = rng.integers(1, k_eff + 1, size=batch_size)
        neigh_idx = nn_indices[anchor_idx, neigh_col]

        anchors = X_min_2d[anchor_idx]
        neighbours = X_min_2d[neigh_idx]

        # Each circle sits at the midpoint of its (anchor, neighbour) pair with
        # a radius of half their separation.
        centers = 0.5 * (anchors + neighbours)
        radii = 0.5 * np.linalg.norm(anchors - neighbours, axis=1)
        # Coincident pairs would give a zero radius; nudge it up so the
        # samplers below never divide by zero.
        radii = np.maximum(radii, 1e-12)

        # Fill the circles/balls uniformly. The 2-D case has a cheaper
        # dedicated routine; everything else goes through the general d-D one.
        if d == 2:
            return uniform_in_disk_vec(rng, centers, radii)
        return uniform_in_ball_batch(rng, centers, radii)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def get_params(self):
        params = super().get_params()
        params.update({
            "k": self.k,
            "chunk_size": self.chunk_size,
        })
        return params



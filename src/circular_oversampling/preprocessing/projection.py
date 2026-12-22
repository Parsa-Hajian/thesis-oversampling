"""
Moving between the original features and the space we do geometry in.

The circular oversampler reasons about circles, radii and directions. That's
easy to picture and cheap in 2-D, so by default (``use_pca=True``) we drop the
data onto its top two principal components, do all the geometric work there,
and lift the synthetic points back out with PCA's inverse transform.

The trade-off is real: two components throw away whatever variance the rest of
the dimensions carried. Setting ``use_pca=False`` keeps everything in the full
d-dimensional space -- circles become d-dimensional balls, distances and
clustering use every feature -- at the cost of the geometric primitives (ball
sampling, the vMF directional bias) having to work in d dimensions.

``to_2d`` and ``from_2d`` are a matched pair: hand the PCA model that ``to_2d``
returns straight back to ``from_2d`` and the round trip lines up.
"""

import numpy as np
from sklearn.decomposition import PCA


def to_2d(X, random_state=0, use_pca=True):
    """Move ``X`` into the working space, returning ``(X_proj, pca_model)``.

    With ``use_pca=True`` this fits a 2-component PCA and returns the projected
    data plus the fitted model. With ``use_pca=False`` it returns the data
    untouched and ``None`` for the model, so downstream geometry runs in the
    original d dimensions.

    ``pca_model`` is ``None`` in two cases -- PCA was switched off, *or* the
    input was already 2-D and there was nothing to project. Either way
    ``from_2d`` knows to pass those points straight through. Copies are returned
    on the no-PCA paths so callers can't mutate the caller's array in place.
    """
    X = np.asarray(X, dtype=np.float64)

    if not use_pca:
        return X.copy(), None

    # Already 2-D: PCA would be a no-op (or a needless rotation), so skip it.
    if X.shape[1] == 2:
        return X.copy(), None

    pca = PCA(n_components=2, random_state=random_state)
    X2d = pca.fit_transform(X)
    return X2d, pca


def from_2d(X_proj, pca_model):
    """Invert ``to_2d``: send working-space points back to feature space.

    Pass the ``pca_model`` you got from ``to_2d``. If it's ``None`` the points
    are already in the original space (PCA was off or unused), so they're
    returned as a copy; otherwise PCA's inverse transform lifts them back.
    """
    X_proj = np.asarray(X_proj, dtype=np.float64)

    if pca_model is None:
        return X_proj.copy()

    return pca_model.inverse_transform(X_proj)

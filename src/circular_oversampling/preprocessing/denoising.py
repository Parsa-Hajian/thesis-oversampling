"""
Optional cleaning step run before oversampling.

Oversamplers amplify whatever they're seeded from, so a mislabelled or
stray minority point gets its noise multiplied into a cluster of synthetic
points sitting in the wrong place. Cleaning first keeps that from happening.
Three strategies sit behind the single ``denoise`` entry point:

* **Tomek links** -- drops the majority member of each closest opposite-class
  pair, sharpening the boundary (imblearn's ``TomekLinks``).
* **ENN** -- drops points their own k-NN neighbourhood would misclassify, i.e.
  points surrounded by the other class (imblearn's ``EditedNearestNeighbours``).
* **DBSCAN** -- density-clusters the minority class and throws away whatever it
  labels as noise. This is the only one that touches minority points directly.
"""

import numpy as np


def _denoise_tomek(X, y):
    """Drop Tomek-link majority points via imblearn."""
    from imblearn.under_sampling import TomekLinks

    tl = TomekLinks()
    X_clean, y_clean = tl.fit_resample(X, y)
    return X_clean, y_clean


def _denoise_enn(X, y):
    """Edited Nearest Neighbours cleanup via imblearn."""
    from imblearn.under_sampling import EditedNearestNeighbours

    enn = EditedNearestNeighbours()
    X_clean, y_clean = enn.fit_resample(X, y)
    return X_clean, y_clean


def _denoise_dbscan(X, y, eps=0.5, min_samples=5):
    """Drop minority points DBSCAN flags as noise; leave the majority alone.

    Unlike Tomek/ENN, we run DBSCAN on the minority subset by itself. Fitting on
    the full data would let the dense majority swallow the minority into its
    clusters and defeat the purpose. Points DBSCAN can't attach to any dense
    region (label ``-1``) are the isolated outliers we want gone. ``eps`` and
    ``min_samples`` are DBSCAN's usual radius / core-point threshold knobs.
    """
    from sklearn.cluster import DBSCAN

    # Whichever class is rarer is the minority -- don't assume a label value.
    classes, counts = np.unique(y, return_counts=True)
    min_lab = classes[np.argmin(counts)]

    minority_mask = (y == min_lab)
    majority_mask = ~minority_mask

    X_min = X[minority_mask]
    db = DBSCAN(eps=eps, min_samples=min_samples)
    db_labels = db.fit_predict(X_min)

    # -1 is DBSCAN's noise label; everything else is a real cluster we keep.
    keep_minority = (db_labels != -1)
    X_min_clean = X_min[keep_minority]
    y_min_clean = y[minority_mask][keep_minority]

    # Stitch the surviving minority back onto the untouched majority.
    X_clean = np.vstack([X[majority_mask], X_min_clean])
    y_clean = np.concatenate([y[majority_mask], y_min_clean])

    return X_clean, y_clean


# --- public API ------------------------------------------------------------

# String name -> handler, so `denoise` stays a thin dispatcher.
_METHODS = {
    "tomek": _denoise_tomek,
    "enn": _denoise_enn,
    "dbscan": _denoise_dbscan,
}


def denoise(X, y, method=None):
    """Clean the data with the chosen strategy; ``method=None`` does nothing.

    Returns ``(X_clean, y_clean)``, which will have fewer rows than the input
    whenever anything was removed. The ``None`` branch returns *copies* so a
    caller that mutates the result can't accidentally reach back and corrupt
    the original arrays -- the resampled branches already return new arrays.
    Anything outside ``{tomek, enn, dbscan}`` raises ``ValueError``.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)

    if method is None:
        return X.copy(), y.copy()

    method = method.lower().strip()
    if method not in _METHODS:
        raise ValueError(
            f"Unknown denoising method '{method}'. "
            f"Supported values: {list(_METHODS.keys())}."
        )

    return _METHODS[method](X, y)

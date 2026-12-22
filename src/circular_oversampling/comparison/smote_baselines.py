"""
Thin wrappers around the oversamplers shipped by **imbalanced-learn**.

These are the reference methods we benchmark the circular oversamplers
against. Rather than call ``imblearn`` directly from the experiment code, we
wrap each one so it inherits from
:class:`~src.circular_oversampling.core.base_oversampler.BaseOversampler` and
speaks the exact same ``fit_resample(X, y)`` interface as our custom samplers.
That way the evaluation loop doesn't have to special-case anything -- every
method, ours or theirs, looks the same from the outside.

Registered baselines
--------------------
=================  ==========================================
Key                Method
=================  ==========================================
``"none"``         No oversampling (identity pass-through)
``"ros"``          Random over-sampling
``"smote"``        SMOTE
``"borderline"``   Borderline-SMOTE (kind="borderline-1")
``"adasyn"``       ADASYN
``"svm_smote"``    SVM-SMOTE
``"kmeans_smote"`` KMeans-SMOTE
=================  ==========================================
"""

import numpy as np
from imblearn.over_sampling import (
    ADASYN,
    SMOTE,
    SVMSMOTE,
    BorderlineSMOTE,
    KMeansSMOTE,
    RandomOverSampler,
)

from src.circular_oversampling.core.base_oversampler import BaseOversampler


# ---------------------------------------------------------------------------
# Concrete baseline classes
# ---------------------------------------------------------------------------

class NoOversampling(BaseOversampler):
    """Does nothing -- hands the data straight back.

    This is the control condition: it tells us how the classifier does when
    the class imbalance is left completely untouched, which is the number
    every real oversampler has to beat.
    """

    def fit_resample(self, X, y):
        """Return fresh copies of *X* and *y*, unchanged."""
        # Copy so callers can't accidentally mutate the originals through us.
        return np.array(X, dtype=np.float64, copy=True), np.array(y, copy=True)


class RandomOversampling(BaseOversampler):
    """Random over-sampling with replacement.

    The simplest thing that could work: just duplicate existing minority
    samples at random until the classes are balanced. No new points are
    synthesised.

    Parameters
    ----------
    sampling_strategy : float, default=1.0
        Desired minority-to-majority ratio after resampling.
    random_state : int or None, default=42
    """

    def fit_resample(self, X, y):
        sampler = RandomOverSampler(
            sampling_strategy=self.sampling_strategy,
            random_state=self.random_state,
        )
        return sampler.fit_resample(X, y)


class SMOTEOversampling(BaseOversampler):
    """Synthetic Minority Over-sampling Technique (SMOTE).

    The classic method: interpolate new minority points along the line
    segments joining each minority sample to its ``k_neighbors`` nearest
    minority neighbours.

    Parameters
    ----------
    k_neighbors : int, default=5
    sampling_strategy : float, default=1.0
    random_state : int or None, default=42
    """

    def __init__(self, k_neighbors=5, sampling_strategy=1.0, random_state=42):
        super().__init__(
            sampling_strategy=sampling_strategy, random_state=random_state
        )
        self.k_neighbors = k_neighbors

    def fit_resample(self, X, y):
        sampler = SMOTE(
            k_neighbors=self.k_neighbors,
            sampling_strategy=self.sampling_strategy,
            random_state=self.random_state,
        )
        return sampler.fit_resample(X, y)

    def get_params(self):
        # Add our own hyper-parameter on top of what the base class reports.
        params = super().get_params()
        params["k_neighbors"] = self.k_neighbors
        return params


class BorderlineSMOTEOversampling(BaseOversampler):
    """Borderline-SMOTE (kind 1).

    A targeted variant of SMOTE: instead of oversampling everywhere, it only
    synthesises around minority points sitting near the decision boundary,
    where the classifier is most likely to be confused.

    Parameters
    ----------
    k_neighbors : int, default=5
    m_neighbors : int, default=10
    sampling_strategy : float, default=1.0
    random_state : int or None, default=42
    """

    def __init__(
        self, k_neighbors=5, m_neighbors=10, sampling_strategy=1.0,
        random_state=42
    ):
        super().__init__(
            sampling_strategy=sampling_strategy, random_state=random_state
        )
        self.k_neighbors = k_neighbors
        self.m_neighbors = m_neighbors

    def fit_resample(self, X, y):
        sampler = BorderlineSMOTE(
            k_neighbors=self.k_neighbors,
            m_neighbors=self.m_neighbors,
            sampling_strategy=self.sampling_strategy,
            random_state=self.random_state,
            kind="borderline-1",
        )
        return sampler.fit_resample(X, y)

    def get_params(self):
        params = super().get_params()
        params["k_neighbors"] = self.k_neighbors
        params["m_neighbors"] = self.m_neighbors
        return params


class ADASYNOversampling(BaseOversampler):
    """Adaptive Synthetic Sampling (ADASYN).

    Like SMOTE, but the number of synthetic points generated per minority
    sample adapts to how hard that sample is to learn -- crowded, majority-
    surrounded points get more synthetic company.

    Parameters
    ----------
    n_neighbors : int, default=5
    sampling_strategy : float, default=1.0
    random_state : int or None, default=42
    """

    def __init__(self, n_neighbors=5, sampling_strategy=1.0, random_state=42):
        super().__init__(
            sampling_strategy=sampling_strategy, random_state=random_state
        )
        self.n_neighbors = n_neighbors

    def fit_resample(self, X, y):
        sampler = ADASYN(
            n_neighbors=self.n_neighbors,
            sampling_strategy=self.sampling_strategy,
            random_state=self.random_state,
        )
        return sampler.fit_resample(X, y)

    def get_params(self):
        params = super().get_params()
        params["n_neighbors"] = self.n_neighbors
        return params


class SVMSMOTEOversampling(BaseOversampler):
    """SVM-SMOTE -- SMOTE guided by SVM support vectors.

    Trains an SVM first and uses its support vectors to decide where the
    boundary is, then generates synthetic samples along those directions.

    Parameters
    ----------
    k_neighbors : int, default=5
    m_neighbors : int, default=10
    sampling_strategy : float, default=1.0
    random_state : int or None, default=42
    """

    def __init__(
        self, k_neighbors=5, m_neighbors=10, sampling_strategy=1.0,
        random_state=42
    ):
        super().__init__(
            sampling_strategy=sampling_strategy, random_state=random_state
        )
        self.k_neighbors = k_neighbors
        self.m_neighbors = m_neighbors

    def fit_resample(self, X, y):
        sampler = SVMSMOTE(
            k_neighbors=self.k_neighbors,
            m_neighbors=self.m_neighbors,
            sampling_strategy=self.sampling_strategy,
            random_state=self.random_state,
        )
        return sampler.fit_resample(X, y)

    def get_params(self):
        params = super().get_params()
        params["k_neighbors"] = self.k_neighbors
        params["m_neighbors"] = self.m_neighbors
        return params


class KMeansSMOTEOversampling(BaseOversampler):
    """KMeans-SMOTE -- cluster-based SMOTE.

    Clusters the data with k-means first and only oversamples inside clusters
    that are already minority-heavy, which keeps it from planting synthetic
    points in noisy or majority-dominated regions.

    Parameters
    ----------
    k_neighbors : int, default=5
    kmeans_estimator : int, default=3
        Number of clusters for KMeans.
    sampling_strategy : float, default=1.0
    random_state : int or None, default=42
    """

    def __init__(
        self, k_neighbors=5, kmeans_estimator=3, sampling_strategy=1.0,
        random_state=42
    ):
        super().__init__(
            sampling_strategy=sampling_strategy, random_state=random_state
        )
        self.k_neighbors = k_neighbors
        self.kmeans_estimator = kmeans_estimator

    def fit_resample(self, X, y):
        sampler = KMeansSMOTE(
            k_neighbors=self.k_neighbors,
            kmeans_estimator=self.kmeans_estimator,
            sampling_strategy=self.sampling_strategy,
            random_state=self.random_state,
            # "auto" lets imblearn pick which clusters count as minority-heavy
            # enough to be worth oversampling.
            cluster_balance_threshold="auto",
        )
        return sampler.fit_resample(X, y)

    def get_params(self):
        params = super().get_params()
        params["k_neighbors"] = self.k_neighbors
        params["kmeans_estimator"] = self.kmeans_estimator
        return params


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

BASELINES = {
    "none": NoOversampling,
    "ros": RandomOversampling,
    "smote": SMOTEOversampling,
    "borderline_smote": BorderlineSMOTEOversampling,
    "adasyn": ADASYNOversampling,
    "svm_smote": SVMSMOTEOversampling,
    "kmeans_smote": KMeansSMOTEOversampling,
}


def get_baseline(name, **kwargs):
    """Build one baseline oversampler by its registry key.

    Parameters
    ----------
    name : str
        One of the keys in :data:`BASELINES`.
    **kwargs
        Forwarded to the constructor (e.g. ``sampling_strategy``,
        ``random_state``, ``k_neighbors``). Constructors quietly ignore
        arguments they don't take, which is why the same kwargs can be passed
        to any baseline.

    Returns
    -------
    oversampler : BaseOversampler

    Raises
    ------
    KeyError
        If *name* is not in the registry.
    """
    if name not in BASELINES:
        raise KeyError(
            f"Unknown baseline '{name}'. Available: {list(BASELINES.keys())}"
        )
    return BASELINES[name](**kwargs)


def get_all_baselines(**kwargs):
    """Instantiate every baseline at once, keyed by name.

    Convenient for the experiment runner, which sweeps the whole set with a
    shared configuration (same ``random_state``, ``sampling_strategy``, ...).

    Parameters
    ----------
    **kwargs
        Common keyword arguments forwarded to every constructor.

    Returns
    -------
    baselines : dict[str, BaseOversampler]
    """
    return {name: cls(**kwargs) for name, cls in BASELINES.items()}


def list_baseline_names():
    """List the registered baseline keys."""
    return list(BASELINES.keys())

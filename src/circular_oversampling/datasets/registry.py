"""
A small, hand-maintained registry of facts about each benchmark dataset.

For every dataset we keep its size, feature count, imbalance ratio, where it
came from (KEEL or UCI), and what value marks the minority class in the raw
file. The experiment runner and the reporting code both read from here so that
those numbers are stated in exactly one place.

Imbalance Ratio (IR)
--------------------
IR = ``n_majority / n_minority``. The larger it is, the more skewed the
classes -- an IR of 1.0 would be perfectly balanced.
"""

from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

DATASETS: Dict[str, Dict[str, Any]] = {
    "ecoli1": {
        "samples": 336,
        "features": 7,
        "ir": 3.36,
        "source": "KEEL",
        "minority_class": "positive",
    },
    "ecoli2": {
        "samples": 336,
        "features": 7,
        "ir": 5.46,
        "source": "KEEL",
        "minority_class": "positive",
    },
    "ecoli3": {
        "samples": 336,
        "features": 7,
        "ir": 8.6,
        "source": "KEEL",
        "minority_class": "positive",
    },
    "glass1": {
        "samples": 214,
        "features": 9,
        "ir": 1.82,
        "source": "KEEL",
        "minority_class": "positive",
    },
    "glass4": {
        "samples": 214,
        "features": 9,
        "ir": 15.47,
        "source": "KEEL",
        "minority_class": "positive",
    },
    "yeast1": {
        "samples": 1484,
        "features": 8,
        "ir": 2.46,
        "source": "KEEL",
        "minority_class": "positive",
    },
    "yeast3": {
        "samples": 1484,
        "features": 8,
        "ir": 8.1,
        "source": "KEEL",
        "minority_class": "positive",
    },
    "new-thyroid1": {
        "samples": 215,
        "features": 5,
        "ir": 5.14,
        "source": "KEEL",
        "minority_class": "positive",
    },
    "haberman": {
        "samples": 306,
        "features": 3,
        "ir": 2.78,
        "source": "UCI",
        "minority_class": 1,
    },
    "vehicle0": {
        "samples": 846,
        "features": 18,
        "ir": 3.25,
        "source": "KEEL",
        "minority_class": "positive",
    },
    "pima": {
        "samples": 768,
        "features": 8,
        "ir": 1.87,
        "source": "UCI",
        "minority_class": 1,
    },
    "wisconsin": {
        # 683 usable rows after the 16 rows with missing attribute values are
        # dropped by the loader (the raw UCI file has 699).
        "samples": 683,
        "features": 9,
        "ir": 1.86,
        "source": "UCI",
        "minority_class": 1,
    },
    "heart": {
        # Statlog heart (270 instances, 13 features), which is what the loader
        # provides and the experiments use.
        "samples": 270,
        "features": 13,
        "ir": 1.25,
        "source": "UCI",
        "minority_class": 1,
    },
    "ionosphere": {
        "samples": 351,
        "features": 34,
        "ir": 1.79,
        "source": "UCI",
        "minority_class": "b",
    },
    "sms_spam": {
        "samples": 5574,
        "features": 64,  # dimensionality after the TF-IDF + SVD reduction
        "ir": 4827 / 747,  # 4827 ham vs 747 spam, ~6.46
        "source": "UCI",
        "minority_class": 1,
        "domain": "NLP",  # the one text dataset; the rest are tabular
        "raw_features": "TF-IDF(1-2 grams, sublinear) + TruncatedSVD",
    },
}


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------

def get_dataset_info(name):
    """Look up the metadata dict for one dataset.

    Parameters
    ----------
    name : str
        Dataset name (must match a key in :data:`DATASETS`).

    Returns
    -------
    info : dict
        Keys: ``samples``, ``features``, ``ir``, ``source``,
        ``minority_class``.

    Raises
    ------
    KeyError
        If *name* is not in the registry.
    """
    if name not in DATASETS:
        # Fail loudly with the valid options rather than returning None.
        raise KeyError(
            f"Unknown dataset '{name}'. "
            f"Available: {list(DATASETS.keys())}"
        )
    return DATASETS[name]


def list_datasets():
    """List every registered dataset name, in insertion order."""
    return list(DATASETS.keys())


def list_datasets_by_ir(ascending=True):
    """List dataset names ordered by imbalance ratio.

    Handy for sweeping experiments from the easiest (most balanced) datasets
    to the hardest.

    Parameters
    ----------
    ascending : bool, default=True
        If ``True``, least imbalanced first.

    Returns
    -------
    names : list[str]
    """
    return sorted(DATASETS, key=lambda n: DATASETS[n]["ir"], reverse=not ascending)


def filter_datasets(source=None, min_ir=None, max_ir=None):
    """Pick out the datasets that satisfy every filter you pass.

    Any argument left as ``None`` is simply ignored, so calling this with no
    arguments returns everything.

    Parameters
    ----------
    source : str or None
        Filter by data source (e.g. ``"KEEL"`` or ``"UCI"``).
    min_ir : float or None
        Minimum imbalance ratio (inclusive).
    max_ir : float or None
        Maximum imbalance ratio (inclusive).

    Returns
    -------
    names : list[str]
    """
    result: List[str] = []
    for name, info in DATASETS.items():
        # Skip anything that fails a filter that was actually supplied.
        if source is not None and info["source"].upper() != source.upper():
            continue
        if min_ir is not None and info["ir"] < min_ir:
            continue
        if max_ir is not None and info["ir"] > max_ir:
            continue
        result.append(name)
    return result

"""
The metrics we score imbalanced binary problems with.

Plain accuracy is useless here -- a classifier that always predicts the
majority class scores 95%+ and learns nothing. So the whole panel below is
built around the minority (positive) class, which is what we actually care
about. The CV loop only ever calls ``compute_all_metrics``; the individual
functions are exposed mostly for testing and ad-hoc use.

What each one tells you:

* **AUC** -- ranking quality across all thresholds; needs probability scores.
* **G-Mean** -- balances catching positives against not flooding with false
  positives; collapses to zero if either side is ignored.
* **F-Measure** -- F1 on the positive class.
* **Balanced Accuracy** -- mean of the per-class recalls.
* **Precision** -- of the points we called positive, how many really were.
* **Sensitivity** -- of the real positives, how many we caught (recall/TPR).
"""

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ---- individual metrics ---------------------------------------------------

def g_mean(y_true, y_pred):
    """Geometric mean of the per-class recalls (in [0, 1], higher is better).

    Working straight off the confusion matrix keeps this general: the diagonal
    holds the correctly-classified count per class, and dividing by the row sum
    gives that class's recall. Taking the geometric mean is what makes G-Mean
    unforgiving -- ignore one class entirely and its recall is 0, which drags
    the whole product (and the score) to 0 no matter how good the other side is.
    """
    cm = confusion_matrix(y_true, y_pred)

    # Rows sum to the true count per class; clip(min=1) just dodges a divide-by
    # -zero for any class absent from y_true (leaves that recall at 0/1 = 0).
    per_class_recall = cm.diagonal() / cm.sum(axis=1).clip(min=1)
    return float(np.sqrt(np.prod(per_class_recall)))


def auc_score(y_true, y_prob):
    """ROC AUC, or NaN when it can't be defined.

    Two ways it's undefined: no probabilities were supplied (``y_prob is
    None``), or the fold happens to hold a single class so there's nothing to
    rank against. Both are real on the small, skewed folds we run, so we return
    NaN and let the nan-aware aggregation skip them rather than crash.
    """
    if y_prob is None:
        return np.nan
    if len(np.unique(y_true)) < 2:
        return np.nan
    return float(roc_auc_score(y_true, y_prob))


# ---- the one the pipeline calls -------------------------------------------

def compute_all_metrics(y_true, y_pred, y_prob=None):
    """Score one fold across the whole panel and return a name->value dict.

    ``y_prob`` (positive-class probabilities) is optional and only feeds AUC.
    ``zero_division=0`` on precision/F1/recall means an empty prediction set
    scores 0 instead of raising -- again, a real possibility on skewed folds.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return {
        "auc": auc_score(y_true, y_prob),
        "g_mean": g_mean(y_true, y_pred),
        "f_measure": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
    }


# The order tables and plots iterate in -- keep it stable so column layouts in
# saved results don't shuffle between runs.
METRIC_NAMES = [
    "auc",
    "g_mean",
    "f_measure",
    "balanced_accuracy",
    "precision",
    "sensitivity",
]

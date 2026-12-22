"""
Stratified K-fold CV that oversamples *inside* each fold.

The one rule that trips people up when benchmarking oversamplers: synthetic
points must be born from the training split only. Resample before you split and
you leak neighbours of the test points into training, so scores look great and
mean nothing. Everything here is built around keeping the test fold pristine.

Two entry points:

* ``cross_validate_with_oversampling`` -- you hand it already-built objects.
* ``evaluate_pipeline`` -- you hand it factories (or names) and it rebuilds
  fresh objects each call; slightly more convenient for sweeps.
"""

import logging
import warnings
from copy import deepcopy

import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.circular_oversampling.evaluation.metrics import METRIC_NAMES, compute_all_metrics

logger = logging.getLogger(__name__)


def cross_validate_with_oversampling(
    X,
    y,
    oversampler,
    classifier,
    n_folds=5,
    random_state=42,
):
    """Run stratified K-fold CV, resampling only the training fold each round.

    ``oversampler`` is anything with a ``fit_resample`` method, or ``None`` for
    the untouched baseline. ``classifier`` needs ``fit``/``predict``, and
    ``predict_proba`` too if you want a meaningful AUC.

    Returns a dict with the raw per-fold metrics under ``"folds"`` plus their
    ``"median"``, ``"mean"`` and ``"std"`` summaries across folds. We report
    the median as the headline number because a single unlucky fold can drag
    the mean around, especially on the tiny minority classes we deal with here.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)

    # Shuffled + stratified so every fold keeps the same class ratio; the seed
    # pins the split so two runs land on identical folds.
    skf = StratifiedKFold(
        n_splits=n_folds, shuffle=True, random_state=random_state
    )

    fold_results = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # The whole point of the protocol: resample the training split alone.
        if oversampler is not None:
            try:
                X_train_res, y_train_res = oversampler.fit_resample(
                    X_train, y_train
                )
            except Exception as exc:
                # Some oversamplers choke on degenerate folds (e.g. a class too
                # small for their k). Don't kill the run -- log it and train on
                # the raw fold so the comparison still has a data point.
                logger.warning(
                    "Fold %d: oversampling failed (%s). "
                    "Falling back to original training data.",
                    fold_idx,
                    exc,
                )
                X_train_res, y_train_res = X_train, y_train
        else:
            X_train_res, y_train_res = X_train, y_train

        # deepcopy so state from a previous fold can never bleed in.
        clf = deepcopy(classifier)

        # Convergence chatter from MLP/logistic regression is expected on these
        # small folds and would drown the logs -- silence it just for the fit.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(X_train_res, y_train_res)

        y_pred = clf.predict(X_test)

        # AUC needs scores, not hard labels. Grab the positive-class column when
        # the model can give probabilities; otherwise leave it None and the
        # metrics layer will report AUC as NaN.
        y_prob = None
        if hasattr(clf, "predict_proba"):
            try:
                proba = clf.predict_proba(X_test)
                # Binary problem: column 1 is the positive class because
                # sklearn sorts classes_ ascending and 1 > 0.
                y_prob = proba[:, 1] if proba.shape[1] == 2 else None
            except Exception:
                y_prob = None

        fold_metrics = compute_all_metrics(y_test, y_pred, y_prob)
        fold_results.append(fold_metrics)

        logger.debug(
            "Fold %d: %s",
            fold_idx,
            {k: f"{v:.4f}" for k, v in fold_metrics.items()},
        )

    aggregated = _aggregate_fold_results(fold_results)
    aggregated["folds"] = fold_results  # keep the raw folds alongside summaries
    return aggregated


def evaluate_pipeline(
    X,
    y,
    oversampler_factory,
    classifier_factory,
    n_folds=5,
    random_state=42,
):
    """Same as ``cross_validate_with_oversampling`` but takes factories.

    Pass zero-arg callables (``oversampler_factory`` may be ``None``) and this
    builds one fresh object of each before delegating. The classifier gets
    deepcopied per fold downstream anyway, so the factory route mainly saves you
    from constructing the objects by hand. Return shape is identical.
    """
    oversampler = oversampler_factory() if oversampler_factory is not None else None
    classifier = classifier_factory()
    return cross_validate_with_oversampling(
        X, y, oversampler, classifier, n_folds=n_folds, random_state=random_state
    )


# --- internals -------------------------------------------------------------

def _aggregate_fold_results(fold_results):
    """Collapse a list of per-fold metric dicts into median/mean/std summaries.

    Uses the ``nan``-aware reductions throughout: AUC comes back as NaN on
    single-class folds, and we'd rather summarise the folds that do have a
    value than let one NaN poison the whole average. ``ddof=1`` gives the
    sample std; with a single fold there's nothing to spread over, so we report
    0.0 rather than NaN.
    """
    arrays = {}
    for metric in METRIC_NAMES:
        values = np.array(
            [fold[metric] for fold in fold_results], dtype=np.float64
        )
        arrays[metric] = values

    median = {m: float(np.nanmedian(v)) for m, v in arrays.items()}
    mean = {m: float(np.nanmean(v)) for m, v in arrays.items()}
    std = {m: float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0
           for m, v in arrays.items()}

    return {"median": median, "mean": mean, "std": std}

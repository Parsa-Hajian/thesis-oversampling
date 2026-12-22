"""
A tiny driver for running one (dataset, method, classifier) combination.

I use this constantly while developing: it is the fastest way to sanity-check
a new oversampler or debug a fold that blows up, without waiting for the whole
experiment matrix in run_all.py to grind through.

Usage:
    python experiments/run_single.py --dataset ecoli1 --method smote --classifier knn
"""

import argparse
import sys
from pathlib import Path

import numpy as np

# The scripts live two levels below the repo root; put the root on the path
# so the `src.circular_oversampling.*` imports below resolve when this file is
# run directly (e.g. `python experiments/circular_oversampling/run_single.py`).
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.circular_oversampling.datasets.loader import load_dataset
from src.circular_oversampling.comparison.smote_baselines import get_baseline, BASELINES
from src.circular_oversampling.core.circular_smote import CircularSMOTE
from src.circular_oversampling.core.gvm_oversampler import GravityVonMises
from src.circular_oversampling.evaluation.classifiers import get_classifier
from src.circular_oversampling.evaluation.cross_validation import cross_validate_with_oversampling


# The two oversamplers developed in this thesis. Baselines (SMOTE and friends)
# come from the imbalanced-learn wrappers in smote_baselines instead.
PROPOSED_METHODS = {
    "circular_smote": CircularSMOTE,
    "gravity_vonmises": GravityVonMises,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--classifier", default="knn")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Dataset: {args.dataset}")
    print(f"Method: {args.method}")
    print(f"Classifier: {args.classifier}")
    print(f"Folds: {args.folds}")
    print()

    # Pull in the data and echo a quick profile: knowing the imbalance ratio
    # up front makes it obvious whether a poor score is the method's fault or
    # just a very skewed problem.
    X, y = load_dataset(args.dataset)
    print(f"Loaded: {X.shape[0]} samples, {X.shape[1]} features")
    classes, counts = np.unique(y, return_counts=True)
    print(f"Class distribution: {dict(zip(classes, counts))}")
    print(f"IR: {max(counts)/min(counts):.2f}")
    print()

    # Resolve the method name to an oversampler. Baselines and our proposed
    # methods live in separate registries, so check both before giving up.
    if args.method in BASELINES:
        oversampler = get_baseline(args.method, random_state=args.seed)
    elif args.method in PROPOSED_METHODS:
        oversampler = PROPOSED_METHODS[args.method](random_state=args.seed)
    else:
        raise ValueError(f"Unknown method: {args.method}")

    clf = get_classifier(args.classifier)

    # Oversampling happens inside each training fold (never on the test fold),
    # which is the whole point of routing through this helper.
    results = cross_validate_with_oversampling(
        X, y, oversampler, clf, n_folds=args.folds, random_state=args.seed,
    )

    print("Results (median across folds):")
    for metric, value in results["median"].items():
        print(f"  {metric}: {value:.4f}")

    print("\nPer-fold values:")
    for fold_idx, fold in enumerate(results["folds"]):
        print(f"  Fold {fold_idx}: {', '.join(f'{k}={v:.4f}' for k, v in fold.items())}")


if __name__ == "__main__":
    main()

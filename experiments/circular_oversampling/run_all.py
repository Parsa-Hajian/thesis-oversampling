"""
Master experiment runner -- the script that produces the main results table.

Everything about the sweep is driven by configs/experiment.yaml so the code
stays fixed while the study can grow. Conceptually it is one big nested loop:

  for each seed-selection strategy (custom, gaussian)
    for each dataset
      for each method (our proposals + the baselines)
        for each classifier
          5-fold CV, oversampling applied inside each training fold
          keep the median metric across folds

The flat table of results lands in results/tables/ as CSV, which is then
consumed downstream by populate_latex.py and the figure generators.

Usage:
    python experiments/run_all.py
    python experiments/run_all.py --config configs/experiment.yaml
    python experiments/run_all.py --dataset ecoli1 --method gvm_global_exhaustive
"""

import argparse
import os
import sys
import time
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.circular_oversampling.core.circular_smote import CircularSMOTE
from src.circular_oversampling.core.gvm_oversampler import GravityVonMises
from src.circular_oversampling.seed_selection.selector import SeedSelector
from src.circular_oversampling.seed_selection.gaussian import GaussianSeedSelector
from src.circular_oversampling.comparison.smote_baselines import get_baseline
from src.circular_oversampling.evaluation.classifiers import get_classifier
from src.circular_oversampling.evaluation.cross_validation import cross_validate_with_oversampling
from src.circular_oversampling.datasets.loader import load_dataset


# Maps the "class" string in the YAML config to the actual class object.
# Baselines are not listed here; they are built through get_baseline instead.
METHOD_CLASSES = {
    "circular_smote": CircularSMOTE,
    "gravity_vonmises": GravityVonMises,
}


def create_oversampler(method_config, random_state=42):
    """Instantiate one of our proposed oversamplers from its YAML block."""
    cls_name = method_config["class"]
    params = method_config.get("params", {})
    params["random_state"] = random_state
    # Default to fully balancing the classes unless the config overrides it.
    params["sampling_strategy"] = params.get("sampling_strategy", 1.0)
    return METHOD_CLASSES[cls_name](**params)


def run_single_experiment(dataset_name, method_name, method_config, classifier_name,
                          seed_strategy=None, denoise_method=None,
                          cv_folds=5, random_state=42):
    """
    Evaluate one (dataset, method, classifier) cell of the matrix.

    Returns a flat dict -- one row of the eventual results table -- carrying
    both the identifying columns and every median/std metric.
    """
    X, y = load_dataset(dataset_name)

    # Baselines and proposed methods are built through different factories.
    if method_config.get("is_baseline", False):
        oversampler = get_baseline(method_name, random_state=random_state)
    else:
        oversampler = create_oversampler(method_config, random_state=random_state)

    clf = get_classifier(classifier_name)

    results = cross_validate_with_oversampling(
        X, y, oversampler, clf,
        n_folds=cv_folds,
        random_state=random_state,
    )

    # Flatten the nested result dict into one row: the median columns are the
    # headline numbers, the std columns let us report spread later.
    return {
        "dataset": dataset_name,
        "method": method_name,
        "classifier": classifier_name,
        "seed_strategy": seed_strategy or "none",
        "denoise": denoise_method or "none",
        **{f"{k}_median": v for k, v in results["median"].items()},
        **{f"{k}_std": v for k, v in results["std"].items()},
    }


def run_full_experiment(config_path="configs/experiment.yaml"):
    """
    Walk the entire experiment matrix defined in the config and write the CSV.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    random_state = config.get("random_state", 42)
    output_dir = Path(config.get("output_dir", "results"))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "tables").mkdir(exist_ok=True)

    # The tabular (KEEL/UCI) and NLP datasets are declared under separate keys
    # in the config; concatenate them into one flat list to iterate over.
    dataset_cfg = config["datasets"]
    datasets = list(dataset_cfg.get("keel_uci", []))
    datasets.extend(dataset_cfg.get("nlp", []))
    seed_strategies = config["seed_strategies"]
    proposed_methods = config["proposed_methods"]
    baselines = config["baselines"]
    classifiers = config["classifiers"]
    cv_folds = config["evaluation"]["cv_folds"]

    all_results = []

    # Size the progress bar up front from the product of every axis, so tqdm
    # can show a meaningful ETA rather than counting blindly.
    n_methods = len(proposed_methods) + len(baselines)
    total = len(seed_strategies) * len(datasets) * n_methods * len(classifiers)

    pbar = tqdm(total=total, desc="Running experiments")

    for seed_config in seed_strategies:
        seed_name = seed_config["name"]

        for dataset_name in datasets:
            # Baselines don't use seed selection, but we still run them under
            # each seed strategy so every strategy has a complete comparison set.
            for baseline_name in baselines:
                for clf_name in classifiers:
                    # One bad cell (e.g. a classifier that won't converge)
                    # shouldn't kill the whole sweep -- log it and move on.
                    try:
                        result = run_single_experiment(
                            dataset_name=dataset_name,
                            method_name=baseline_name,
                            method_config={"is_baseline": True},
                            classifier_name=clf_name,
                            seed_strategy=seed_name,
                            cv_folds=cv_folds,
                            random_state=random_state,
                        )
                        all_results.append(result)
                    except Exception as e:
                        print(f"ERROR: {dataset_name}/{baseline_name}/{clf_name}: {e}")
                    pbar.update(1)

            # Now the methods we are actually proposing in the thesis.
            for method_config in proposed_methods:
                method_name = method_config["name"]
                for clf_name in classifiers:
                    try:
                        result = run_single_experiment(
                            dataset_name=dataset_name,
                            method_name=method_name,
                            method_config=method_config,
                            classifier_name=clf_name,
                            seed_strategy=seed_name,
                            cv_folds=cv_folds,
                            random_state=random_state,
                        )
                        all_results.append(result)
                    except Exception as e:
                        print(f"ERROR: {dataset_name}/{method_name}/{clf_name}: {e}")
                    pbar.update(1)

    pbar.close()

    # Save results: canonical path + dated archive copy for reproducibility.
    df = pd.DataFrame(all_results)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    canonical = output_dir / "tables" / "full_results.csv"
    archive = output_dir / "tables" / f"full_results_{timestamp}.csv"
    df.to_csv(canonical, index=False)
    df.to_csv(archive, index=False)
    print(f"\nResults saved to {canonical} (and archive {archive})")
    print(f"Total experiments: {len(all_results)}")

    return df


def main():
    parser = argparse.ArgumentParser(description="Run oversampling experiments")
    parser.add_argument("--config", default="configs/experiment.yaml",
                       help="Path to experiment config YAML")
    parser.add_argument("--dataset", default=None,
                       help="Run only this dataset (optional)")
    parser.add_argument("--method", default=None,
                       help="Run only this method (optional)")
    args = parser.parse_args()

    # NB: the --dataset/--method filters are accepted for convenience but the
    # canonical run is the full config sweep; single cells go through run_single.
    run_full_experiment(args.config)


if __name__ == "__main__":
    main()

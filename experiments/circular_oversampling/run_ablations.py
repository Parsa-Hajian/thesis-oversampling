"""
run_ablations.py -- denoising, hyperparameter, and timing ablations.

Three sweeps, all writing CSV files into results/tables/:

    ablation_denoise.csv      -- denoising strategy (None / Tomek / ENN)
                                 crossed with four proposed methods on
                                 the 14 tabular datasets, three
                                 representative classifiers.
    ablation_hyperparams.csv  -- one knob varied at a time, everything
                                 else left at its default: kappa_max in
                                 {2, 4, 8, 12, 20}, beta in {0, 0.25,
                                 0.5, 0.75, 1.0}, p in {4, 8, 12, 16},
                                 and gravity_source in {global, local}.
                                 Evaluated on three representative
                                 datasets (ecoli3 = hard, ecoli1 =
                                 moderate, wisconsin = easy) with
                                 random_forest.
    ablation_time.csv         -- mean wall-clock per fit_resample call
                                 for each method on each dataset.

Run
---
    /opt/anaconda3/bin/python experiments/circular_oversampling/run_ablations.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.circular_oversampling.datasets.loader import load_dataset  # noqa: E402
from src.circular_oversampling.datasets.registry import DATASETS  # noqa: E402
from src.circular_oversampling.evaluation.classifiers import (  # noqa: E402
    get_classifier,
)
from src.circular_oversampling.evaluation.cross_validation import (  # noqa: E402
    cross_validate_with_oversampling,
)
from src.circular_oversampling.comparison.smote_baselines import get_baseline  # noqa: E402
from src.circular_oversampling.core.gvm_oversampler import GravityVonMises  # noqa: E402

OUT_DIR = ROOT / "results" / "tables"


# ---------------------------------------------------------------------------
# Denoising ablation
# ---------------------------------------------------------------------------

def denoise_ablation():
    # Denoising only really makes sense on the tabular benchmark, so filter
    # the NLP entries out of the registry before we start.
    tabular = [n for n, info in DATASETS.items()
               if info.get("domain", "tabular") == "tabular"]
    # GVM-CO has a built-in denoise step; Circ-SMOTE does not, so wrap it to
    # apply the same post-hoc filter to its output. That way both methods are
    # ablated under an identical denoising operation.
    from src.circular_oversampling.core.circular_smote import CircularSMOTE
    from src.circular_oversampling.preprocessing.denoising import denoise as _denoise

    class _PostHocDenoise:
        def __init__(self, sampler, method):
            self.sampler, self.method = sampler, method

        def fit_resample(self, X, y):
            Xr, yr = self.sampler.fit_resample(X, y)
            return (Xr, yr) if self.method is None else _denoise(Xr, yr, method=self.method)

    methods = {
        "GVM-CO":  lambda dn: GravityVonMises(denoise_method=dn, random_state=42),
        "Circ-SMOTE": lambda dn: _PostHocDenoise(
            CircularSMOTE(random_state=42), dn),
    }
    classifiers = ["random_forest", "logistic_regression", "knn"]
    rows = []
    for ds in tabular:
        try:
            X, y = load_dataset(ds)
        except Exception as exc:
            print(f"  skip {ds}: {exc}")
            continue
        for method_name, factory in methods.items():
            for denoise in [None, "tomek", "enn"]:
                for clf_name in classifiers:
                    try:
                        sampler = factory(denoise)
                    except TypeError:
                        # This method's constructor doesn't take denoise_method,
                        # so there is nothing to ablate -- skip it quietly.
                        continue
                    clf = get_classifier(clf_name)
                    res = cross_validate_with_oversampling(
                        X, y, sampler, clf, n_folds=5, random_state=42,
                    )
                    rows.append({
                        "dataset": ds,
                        "method": method_name,
                        "denoise": denoise if denoise else "none",
                        "classifier": clf_name,
                        "f_measure_median": res["median"]["f_measure"],
                        "g_mean_median": res["median"]["g_mean"],
                        "auc_median": res["median"]["auc"],
                    })
            print(f"  done denoise {ds}/{method_name}")
    df = pd.DataFrame(rows)
    out = OUT_DIR / "ablation_denoise.csv"
    df.to_csv(out, index=False)
    print(f"  wrote {len(df)} rows to {out}")


# ---------------------------------------------------------------------------
# Hyperparameter sensitivity
# ---------------------------------------------------------------------------

def hyperparam_ablation():
    # Sweep every tabular benchmark so the sensitivity is not tied to a
    # particular difficulty level.
    datasets = [n for n, info in DATASETS.items()
                if info.get("domain", "tabular") == "tabular"]
    # One parameter varies at a time; everything else stays at its default,
    # so each sweep isolates the effect of a single knob.
    kappa_sweep = [2.0, 4.0, 8.0, 12.0, 20.0]
    beta_sweep = [0.0, 0.25, 0.5, 0.75, 1.0]
    p_sweep = [4, 8, 12, 16]
    rows = []

    def record(ds, X, y, clf, param, value, sampler):
        # Record the mean and standard deviation of F1 across folds (as well as
        # the median), so the sensitivity table can show mean +/- std.
        res = cross_validate_with_oversampling(
            X, y, sampler, clf, n_folds=5, random_state=42,
        )
        rows.append({
            "dataset": ds, "param": param, "value": value,
            "f_measure_median": res["median"]["f_measure"],
            "f_measure_mean": res["mean"]["f_measure"],
            "f_measure_std": res["std"]["f_measure"],
            "g_mean_median": res["median"]["g_mean"],
            "auc_median": res["median"]["auc"],
        })

    for ds in datasets:
        X, y = load_dataset(ds)
        # Random forest is the fixed classifier for the whole sweep so the
        # numbers across parameters are on equal footing.
        clf = get_classifier("random_forest")
        for k in kappa_sweep:
            record(ds, X, y, clf, "kappa_max", k, GravityVonMises(kappa_max=k, random_state=42))
        for b in beta_sweep:
            record(ds, X, y, clf, "beta", b, GravityVonMises(beta=b, random_state=42))
        for p in p_sweep:
            record(ds, X, y, clf, "p", p, GravityVonMises(p=p, random_state=42))
        # Global gravity uses one attractor for the whole minority class;
        # local uses a per-circle attractor. Compare the two side by side.
        for gsrc in ("global", "local"):
            record(ds, X, y, clf, "gravity_source", gsrc, GravityVonMises(gravity_source=gsrc, random_state=42))
        print(f"  done hp {ds}")
    df = pd.DataFrame(rows)
    out = OUT_DIR / "ablation_hyperparams.csv"
    df.to_csv(out, index=False)
    print(f"  wrote {len(df)} rows to {out}")


# ---------------------------------------------------------------------------
# Execution time
# ---------------------------------------------------------------------------

def time_ablation():
    # Cost is measured on every dataset (tabular and NLP) so the timing table
    # reflects the full range of problem sizes the methods actually see.
    datasets = list(DATASETS.keys())
    methods = {
        "None":      lambda: get_baseline("none", random_state=42),
        "SMOTE":     lambda: get_baseline("smote", random_state=42),
        "B-SMOTE":   lambda: get_baseline("borderline_smote", random_state=42),
        "ADASYN":    lambda: get_baseline("adasyn", random_state=42),
        "GVM-CO":    lambda: GravityVonMises(random_state=42),
    }
    rows = []
    for ds in datasets:
        try:
            X, y = load_dataset(ds)
        except Exception as exc:
            print(f"  skip {ds}: {exc}")
            continue
        for name, factory in methods.items():
            try:
                sampler = factory()
                # Time a single fit_resample on the full data. We are after
                # relative cost between methods, not a rigorous benchmark, so
                # one untimed warm-up is not worth the extra bookkeeping.
                t0 = time.time()
                sampler.fit_resample(X, y)
                dt = time.time() - t0
                rows.append({"dataset": ds, "method": name,
                             "seconds": dt})
            except Exception as exc:
                print(f"  fail {ds}/{name}: {exc}")
        print(f"  done time {ds}")
    df = pd.DataFrame(rows)
    out = OUT_DIR / "ablation_time.csv"
    df.to_csv(out, index=False)
    print(f"  wrote {len(df)} rows to {out}")


def main():
    print("=== denoising ablation ===")
    denoise_ablation()
    print("=== hyperparameter ablation ===")
    hyperparam_ablation()
    print("=== execution time ===")
    time_ablation()


if __name__ == "__main__":
    main()

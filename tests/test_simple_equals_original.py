# test_simple_equals_original.py
# The contract for src/simple: same inputs in, EXACTLY the same numbers out
# as the original engine. Not "close" - identical, bit for bit. If any test
# here fails, the simple rewrite changed the maths and must be fixed.

from pathlib import Path

import numpy as np
import pytest

# originals
from src.circular_oversampling.core.circular_smote import CircularSMOTE
from src.circular_oversampling.core.gvm_oversampler import GravityVonMises
from src.circular_oversampling.datasets.loader import load_dataset as load_original
from src.circular_oversampling.preprocessing.denoising import denoise as denoise_original
from src.circular_oversampling.evaluation.metrics import compute_all_metrics
from src.circular_oversampling.evaluation.cross_validation import (
    cross_validate_with_oversampling,
)
from src.circular_oversampling.evaluation.statistical_tests import (
    friedman_test, holms_posthoc, critical_difference_data,
)

# the simple rewrites
from src.simple.control_model import ControlModel
from src.simple.gvm import SimpleGVM
from src.simple.data import load_dataset as load_simple
from src.simple.denoising import clean_data
from src.simple.metrics import score_everything
from src.simple.cv import run_cross_validation
from src.simple.stats import friedman, holm_posthoc, critical_difference

DATA = Path(__file__).resolve().parent.parent / "data"
DATASETS = ["glass1", "ecoli1", "yeast1"]


def get(name):
    return load_original(name, data_dir=DATA)


# ---------- the loaders agree ------------------------------------------------

@pytest.mark.parametrize("name", DATASETS)
def test_loader_same_arrays(name):
    X_a, y_a = load_original(name, data_dir=DATA)
    X_b, y_b = load_simple(name, data_dir=DATA)
    assert np.array_equal(X_a, X_b)
    assert np.array_equal(y_a, y_b)


# ---------- the control model agrees -----------------------------------------

@pytest.mark.parametrize("name", DATASETS)
@pytest.mark.parametrize("seed", [42, 7])
def test_control_model_identical(name, seed):
    X, y = get(name)
    Xa, ya = CircularSMOTE(random_state=seed).fit_resample(X, y)
    Xb, yb = ControlModel(random_state=seed).fit_resample(X, y)
    assert np.array_equal(Xa, Xb)
    assert np.array_equal(ya, yb)


# ---------- GVM-CO agrees, in all four thesis configurations -----------------

@pytest.mark.parametrize("name", ["glass1", "ecoli1"])
@pytest.mark.parametrize("source", ["global", "local"])
@pytest.mark.parametrize("rule", ["exhaustive", "danger"])
def test_gvm_identical(name, source, rule):
    X, y = get(name)
    Xa, ya = GravityVonMises(
        gravity_source=source, seed_rule=rule, random_state=42
    ).fit_resample(X, y)
    Xb, yb = SimpleGVM(
        gravity_source=source, seed_rule=rule, random_state=42
    ).fit_resample(X, y)
    assert np.array_equal(Xa, Xb)
    assert np.array_equal(ya, yb)


# ---------- denoising agrees --------------------------------------------------

@pytest.mark.parametrize("method", ["tomek", "enn"])
def test_denoising_identical(method):
    X, y = get("glass1")
    Xr, yr = GravityVonMises(random_state=42).fit_resample(X, y)
    Xa, ya = denoise_original(Xr, yr, method=method)
    Xb, yb = clean_data(Xr, yr, method=method)
    assert np.array_equal(Xa, Xb)
    assert np.array_equal(ya, yb)


# ---------- the metric panel agrees -------------------------------------------

def test_metrics_identical():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=300)
    y_pred = rng.integers(0, 2, size=300)
    y_prob = rng.uniform(size=300)
    a = compute_all_metrics(y_true, y_pred, y_prob)
    b = score_everything(y_true, y_pred, y_prob)
    assert a == b   # same keys, same float values, exactly


# ---------- a full cross-validation run agrees --------------------------------

def test_cross_validation_identical():
    from sklearn.tree import DecisionTreeClassifier
    X, y = get("glass1")
    a = cross_validate_with_oversampling(
        X, y, GravityVonMises(random_state=42),
        DecisionTreeClassifier(random_state=42),
    )
    b = run_cross_validation(
        X, y, SimpleGVM(random_state=42),
        DecisionTreeClassifier(random_state=42),
    )
    # medians are what the thesis reports; means and stds must match too
    assert a["median"] == b["median"]
    assert a["mean"] == b["mean"]
    assert a["std"] == b["std"]


# ---------- the statistics agree ----------------------------------------------

def _f1_matrix():
    # the real (datasets x methods) F1 matrix from the thesis results file
    import pandas as pd
    df = pd.read_csv(DATA.parent / "results" / "tables" / "full_results.csv")
    tab = df[df.dataset != "sms_spam"]
    wide = (tab.groupby(["dataset", "method"]).f_measure_median.mean().unstack())
    return wide.values, list(wide.columns)


def test_friedman_identical():
    M, names = _f1_matrix()
    assert friedman_test(M) == friedman(M)


def test_holm_identical():
    M, names = _f1_matrix()
    a = holms_posthoc(M, names)
    b = holm_posthoc(M, names)
    assert np.array_equal(a.values, b.values)


def test_cd_identical():
    M, names = _f1_matrix()
    a = critical_difference_data(M, names)
    b = critical_difference(M, names)
    assert a == b

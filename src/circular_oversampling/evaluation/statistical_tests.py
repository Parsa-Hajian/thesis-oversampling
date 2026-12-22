"""
Non-parametric tests for comparing oversampling methods across many datasets.

This follows the recipe Demsar lays out for benchmarking classifiers -- which
is really the same problem as benchmarking oversamplers. Accuracy differences
across datasets aren't normally distributed, so we rank instead of averaging
raw scores and use rank-based tests throughout.

The flow, once you have a (datasets x methods) score matrix:

1. **Friedman** first -- an omnibus test: are the methods' average ranks
   different at all? If it can't reject, you stop; chasing pairwise
   differences after a non-significant omnibus just manufactures false
   positives.
2. If Friedman rejects, a **post-hoc** test (Holm or Nemenyi) says *which*
   pairs actually differ, with the p-values corrected for all the comparisons.
3. For the paper's CD diagram, ``critical_difference_data`` gives the average
   ranks and the critical difference band.

References
----------
* Demsar, J. (2006). Statistical comparisons of classifiers over multiple
  data sets. *JMLR*, 7, 1--30.
* Garcia, S. & Herrera, F. (2008). An extension on "Statistical comparisons
  of classifiers over multiple data sets" for all pairwise comparisons.
  *JMLR*, 9, 2677--2694.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import friedmanchisquare


def friedman_test(results_matrix):
    """Omnibus Friedman test over the (datasets x methods) score matrix.

    Null hypothesis: every method has the same average rank across the
    datasets. Rows are datasets, columns are methods, higher scores are better.
    Returns ``(chi-squared statistic, p_value)``.

    We insist on at least 3 of each -- Friedman is only defined for 3+ groups,
    and with fewer than 3 datasets the rank statistic has essentially no power,
    so it's better to fail loudly than hand back a meaningless number.
    """
    results_matrix = np.asarray(results_matrix, dtype=np.float64)
    n_datasets, n_methods = results_matrix.shape

    if n_datasets < 3:
        raise ValueError(
            f"Friedman test requires at least 3 datasets, got {n_datasets}."
        )
    if n_methods < 3:
        raise ValueError(
            f"Friedman test requires at least 3 methods, got {n_methods}."
        )

    # scipy wants one positional arg per method, so peel the matrix into columns.
    columns = [results_matrix[:, j] for j in range(n_methods)]
    statistic, p_value = friedmanchisquare(*columns)
    return float(statistic), float(p_value)


def holms_posthoc(results_matrix, method_names):
    """All-pairs comparison with Holm's step-down correction.

    Run this only after Friedman has rejected. It builds every pairwise
    z-statistic from the average ranks and then applies Holm to keep the
    family-wise error rate at alpha despite testing every pair. Result is a
    symmetric DataFrame of adjusted p-values, labelled by ``method_names``.
    """
    results_matrix = np.asarray(results_matrix, dtype=np.float64)
    n_datasets, n_methods = results_matrix.shape
    method_names = list(method_names)

    # Rank each dataset's row. We negate first so that the *best* (highest)
    # score gets rank 1 -- rankdata is ascending by default.
    ranks = np.zeros_like(results_matrix)
    for i in range(n_datasets):
        ranks[i] = stats.rankdata(-results_matrix[i])

    avg_ranks = ranks.mean(axis=0)

    # Standard error of a rank difference under the Friedman null; every pair
    # shares the same denominator, hence it's computed once.
    #   z_ij = (R_i - R_j) / sqrt( k*(k+1) / (6*N) )
    k = n_methods
    N = n_datasets
    denom = np.sqrt(k * (k + 1) / (6.0 * N))

    n_comparisons = k * (k - 1) // 2
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            z = abs(avg_ranks[i] - avg_ranks[j]) / denom
            p = 2.0 * stats.norm.sf(z)  # two-sided
            pairs.append((i, j, z, p))

    # Holm works from the most significant pair outward, so sort ascending by p.
    pairs.sort(key=lambda t: t[3])

    # Step-down: the smallest p is multiplied by the full comparison count, the
    # next by one fewer, and so on. Clamp at 1.0 -- a p-value can't exceed 1.
    adjusted = np.ones(len(pairs))
    for step, (i, j, z, p) in enumerate(pairs):
        adjusted[step] = min(1.0, p * (n_comparisons - step))

    # Holm requires the adjusted sequence to be non-decreasing; once a pair is
    # non-significant, everything less significant must be too. Sweep forward to
    # enforce that.
    for step in range(1, len(adjusted)):
        adjusted[step] = max(adjusted[step], adjusted[step - 1])

    # Scatter the pairwise values into a full symmetric table for easy lookup.
    p_matrix = pd.DataFrame(
        np.ones((k, k)), index=method_names, columns=method_names
    )
    for idx, (i, j, _, _) in enumerate(pairs):
        p_matrix.iloc[i, j] = adjusted[idx]
        p_matrix.iloc[j, i] = adjusted[idx]
    np.fill_diagonal(p_matrix.values, 0.0)  # a method vs itself: no difference

    return p_matrix


def nemenyi_test(results_matrix, method_names):
    """All-pairs Nemenyi test, delegated to ``scikit-posthocs``.

    The Nemenyi alternative to Holm: a single critical distance is applied to
    every pair rather than a step-down chain. We don't reimplement it -- the
    ``scikit_posthocs`` version is well tested -- but it wants long-format
    input, so most of the work here is reshaping. Import is local so the
    dependency is only needed by callers who actually run Nemenyi.
    """
    import scikit_posthocs as sp

    results_matrix = np.asarray(results_matrix, dtype=np.float64)
    method_names = list(method_names)

    # Melt the matrix into (dataset, method, value) rows, the shape the
    # posthoc_nemenyi_friedman entry point expects.
    n_datasets, n_methods = results_matrix.shape
    records = []
    for d in range(n_datasets):
        for m in range(n_methods):
            records.append({
                "dataset": d,
                "method": method_names[m],
                "value": results_matrix[d, m],
            })
    df_long = pd.DataFrame(records)

    p_matrix = sp.posthoc_nemenyi_friedman(
        df_long, y_col="value", group_col="method", block_col="dataset"
    )

    # scikit-posthocs may return rows/cols in its own order; reindex so callers
    # get exactly the method order they passed in.
    p_matrix = p_matrix.reindex(index=method_names, columns=method_names)
    return p_matrix


def critical_difference_data(results_matrix, method_names, alpha=0.05):
    """Everything needed to draw a critical-difference diagram.

    Returns the average rank of each method plus the single CD value: any two
    methods whose average ranks differ by less than CD are considered
    statistically tied at level ``alpha``. Note ranks are "lower is better"
    here (rank 1 = the winner), which is the opposite direction of the raw
    scores and the usual convention for CD plots. The dict also echoes back
    ``n_datasets``/``n_methods``/``alpha`` so the plotting code has its context.
    """
    results_matrix = np.asarray(results_matrix, dtype=np.float64)
    method_names = list(method_names)
    n_datasets, n_methods = results_matrix.shape

    # Same negate-then-rank trick: highest score in a row becomes rank 1.
    ranks = np.zeros_like(results_matrix)
    for i in range(n_datasets):
        ranks[i] = stats.rankdata(-results_matrix[i])

    avg_ranks = ranks.mean(axis=0)

    # Nemenyi critical difference:
    #   CD = q_alpha * sqrt( k*(k+1) / (6*N) )
    # q_alpha is the Studentized-range critical value already divided by sqrt(2)
    # (that's how our lookup table stores it).
    q_alpha = _nemenyi_critical_value(n_methods, alpha)
    cd = q_alpha * np.sqrt(n_methods * (n_methods + 1) / (6.0 * n_datasets))

    rank_dict = {name: float(rank) for name, rank in zip(method_names, avg_ranks)}

    return {
        "avg_ranks": rank_dict,
        "cd": float(cd),
        "n_datasets": n_datasets,
        "n_methods": n_methods,
        "alpha": alpha,
    }


# --- internals -------------------------------------------------------------

# Precomputed q_alpha values (Studentized range / sqrt(2)) for the Nemenyi
# test, keyed by number of methods k. Straight from Demsar (2006), Table 5 --
# tabulating them avoids depending on a Studentized-range implementation for
# the common alphas. 0.05 and 0.10 cover essentially every experiment we run.
_Q_ALPHA_005 = {
    2: 1.960,
    3: 2.344,
    4: 2.569,
    5: 2.728,
    6: 2.850,
    7: 2.949,
    8: 3.031,
    9: 3.102,
    10: 3.164,
    11: 3.219,
    12: 3.268,
    13: 3.313,
    14: 3.354,
    15: 3.391,
}

_Q_ALPHA_010 = {
    2: 1.645,
    3: 2.052,
    4: 2.291,
    5: 2.460,
    6: 2.589,
    7: 2.693,
    8: 2.780,
    9: 2.855,
    10: 2.920,
    11: 2.978,
    12: 3.030,
    13: 3.077,
    14: 3.120,
    15: 3.159,
}


def _nemenyi_critical_value(k, alpha=0.05):
    """Fetch q_alpha (already /sqrt(2)) for k groups, for the CD formula.

    The two tabulated alphas are answered from the lookup tables above. For
    anything else we fall back to computing it from the Studentized-range
    distribution -- the tables are just a fast path, not the only path.
    """
    if alpha == 0.05 and k in _Q_ALPHA_005:
        return _Q_ALPHA_005[k]
    if alpha == 0.10 and k in _Q_ALPHA_010:
        return _Q_ALPHA_010[k]

    # No table entry: the CD formula wants q(alpha, k, inf)/sqrt(2). There's no
    # "infinite df" option, so a very large df (1e6) stands in for the limit --
    # close enough for the critical value to a few decimals.
    from scipy.stats import studentized_range

    q_raw = studentized_range.ppf(1 - alpha, k, df=1e6)
    return q_raw / np.sqrt(2)

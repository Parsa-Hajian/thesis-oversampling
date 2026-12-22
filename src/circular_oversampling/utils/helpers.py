"""
Small shared helpers used throughout the circular-oversampling code.

Nothing fancy here -- just the two bits of bookkeeping that every oversampler
needs before it can start generating points: figuring out which class is the
minority, and translating a sampling strategy into a concrete sample count.
"""

import numpy as np

# Guard value we reuse to keep divisions and radii away from exactly zero.
EPS = 1e-12


def minority_label(y, minority_lab=None):
    """Return the label of the minority class.

    If the caller already knows the minority label (``minority_lab``), we take
    their word for it and hand it straight back. Otherwise we fall back to the
    obvious heuristic: whichever class shows up least often in ``y``.
    """
    if minority_lab is not None:
        return minority_lab
    # np.unique gives sorted classes plus their frequencies; the argmin of the
    # counts points at the rarest class.
    classes, counts = np.unique(y, return_counts=True)
    return classes[np.argmin(counts)]


def n_synth_from_strategy(y, min_lab, sampling_strategy):
    """Work out how many synthetic minority points we actually need.

    There are two ways to ask for oversampling, and which one applies depends
    on the *type* of ``sampling_strategy``:

    * Pass an **int** and it's taken literally -- "make exactly this many".
    * Pass a **float** ``r`` and it's read as a target balance ratio: we top
      the minority up until it reaches ``floor(r * n_majority)`` samples. If
      the class is already at or above that level there is nothing to do and
      we return 0.

    The count is always clamped to be non-negative, so an over-satisfied ratio
    (or a negative int) never asks the caller to generate a negative number of
    points.

    Examples
    --------
    >>> import numpy as np
    >>> y = np.array([0, 0, 0, 0, 0, 1, 1])
    >>> n_synth_from_strategy(y, min_lab=1, sampling_strategy=1.0)
    3
    >>> n_synth_from_strategy(y, min_lab=1, sampling_strategy=10)
    10
    """
    y = np.asarray(y)
    n_min = int(np.sum(y == min_lab))
    n_maj = int(y.size - n_min)

    # Integer strategy -> take the number at face value (but never below 0).
    if isinstance(sampling_strategy, (int, np.integer)):
        return max(0, int(sampling_strategy))

    # Float strategy -> it's a ratio; figure out the target minority size and
    # return the gap between that target and what we already have.
    ratio = float(sampling_strategy)
    target_min = int(np.floor(ratio * n_maj))
    return max(0, target_min - n_min)

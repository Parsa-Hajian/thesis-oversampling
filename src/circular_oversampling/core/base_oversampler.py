"""
Common base class shared by every oversampler in the project.

The idea is simple: no matter whether an oversampler is one of our own
circular methods or a thin wrapper around something from imbalanced-learn, it
subclasses :class:`BaseOversampler` and implements :meth:`fit_resample`. That
way the evaluation pipeline can treat them all interchangeably and never has
to special-case a particular method.
"""

from abc import ABC, abstractmethod

import numpy as np


class BaseOversampler(ABC):
    """Abstract parent for all oversamplers.

    A concrete subclass only has to provide :meth:`fit_resample`, which takes
    the features *X* and labels *y* and returns balanced versions of both. The
    constructor arguments below are the knobs shared by every method; each
    subclass is free to add its own on top.

    Parameters
    ----------
    sampling_strategy : float or int, default=1.0
        How much minority data to synthesise.

        * a **float** is read as the desired minority-to-majority ratio, so
          ``1.0`` gives a perfectly balanced dataset;
        * an **int** is the raw number of synthetic points to create.

    minority_label : int, str, or None, default=None
        Which class to treat as the minority. Leave it ``None`` and we simply
        pick the least-frequent class; set it explicitly when you already know
        (or want to override) that choice.

    random_state : int or None, default=42
        Seed so runs are reproducible.

    use_pca : bool, default=True
        Where the geometry happens. With the default ``True`` we compress down
        to a 2-D PCA subspace, do all the circle/ball work there, and project
        the synthetic points back out via the inverse transform. With
        ``False`` everything (ball sampling, clustering, KNN) stays in the
        original d-dimensional space -- no PCA information is thrown away, but
        the balls are now genuine d-dimensional hyperballs. Beware that in high
        dimensions (d > 10) a hypersphere's volume piles up near its surface,
        so this mode can behave noticeably differently from the 2-D one.
    """

    def __init__(self, sampling_strategy=1.0, minority_label=None,
                 random_state=42, use_pca=True):
        self.sampling_strategy = sampling_strategy
        self.minority_label = minority_label
        self.random_state = random_state
        self.use_pca = use_pca

    @abstractmethod
    def fit_resample(self, X, y):
        """Balance the dataset and hand back the enlarged (X, y).

        This is the one method every subclass must fill in. Given the binary
        problem (*X*, *y*), it returns a new feature matrix and label vector
        made up of the originals plus however many synthetic minority points
        the sampling strategy called for. Shapes grow along the sample axis;
        the number of features is unchanged.
        """

    # ------------------------------------------------------------------
    # Thin wrappers over utils.helpers, kept here for convenience so
    # subclasses don't each have to import the same helpers.
    # ------------------------------------------------------------------

    def _get_minority_label(self, y):
        """Resolve which class is the minority for this run.

        Honours an explicit ``self.minority_label`` if the user set one, and
        otherwise defers to the least-frequent-class rule in the helper.
        """
        # Imported lazily to keep the module import graph light and avoid any
        # circular-import surprises at package load time.
        from src.circular_oversampling.utils.helpers import minority_label as _minority_label
        return _minority_label(y, self.minority_label)

    def _get_n_synth(self, y, min_lab):
        """How many synthetic points this configuration asks for."""
        from src.circular_oversampling.utils.helpers import n_synth_from_strategy
        return n_synth_from_strategy(y, min_lab, self.sampling_strategy)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def __repr__(self):
        # Render as ClassName(param=value, ...) so an instance prints back in
        # roughly the form you'd type to recreate it -- handy in logs.
        params = ", ".join(
            f"{k}={v!r}" for k, v in self.get_params().items()
        )
        return f"{type(self).__name__}({params})"

    def get_params(self):
        """The constructor arguments as a plain dict (subclasses extend this)."""
        return {
            "sampling_strategy": self.sampling_strategy,
            "minority_label": self.minority_label,
            "random_state": self.random_state,
            "use_pca": self.use_pca,
        }

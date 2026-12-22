"""
The pool of classifiers we benchmark the oversamplers against.

I settled on the seven learners that show up again and again in the
imbalanced-learning literature, so results here are comparable with prior work.
Rather than storing estimator *instances*, the registry holds tiny factory
lambdas: calling one hands back a brand-new, unfitted model. That distinction
matters because every CV fold needs its own untouched estimator -- reusing a
fitted object across folds would leak information and quietly inflate scores.

A few of these (KNN, SVM, MLP, logistic regression) care a great deal about
feature scale, so they're bundled with a StandardScaler in a pipeline. The
tree-based models and Gaussian NB are scale-invariant and are left bare.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Fixed seeds everywhere so a given run is reproducible from paper to paper.
# name -> callable that builds one fresh estimator on demand.
CLASSIFIERS = {
    "knn": lambda: make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5),
    ),
    "decision_tree": lambda: DecisionTreeClassifier(random_state=42),
    "svm_rbf": lambda: make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", probability=True, random_state=42),
    ),
    "naive_bayes": lambda: GaussianNB(),
    "mlp": lambda: make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42),
    ),
    "logistic_regression": lambda: make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=42),
    ),
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=100, random_state=42
    ),
}


def get_classifier(name):
    """Build one fresh classifier by name (e.g. ``"knn"``, ``"random_forest"``).

    The returned estimator is unfitted and ready for ``.fit()``. Raises
    ``KeyError`` with the list of valid names if ``name`` isn't registered --
    friendlier than the bare KeyError a plain dict lookup would throw.
    """
    if name not in CLASSIFIERS:
        raise KeyError(
            f"Unknown classifier '{name}'. "
            f"Available: {list(CLASSIFIERS.keys())}"
        )
    return CLASSIFIERS[name]()


def get_all_classifiers():
    """Instantiate every registered classifier at once.

    Handy for a full sweep -- returns ``{name: fresh_estimator}``.
    """
    return {name: factory() for name, factory in CLASSIFIERS.items()}


def list_classifier_names():
    """The names available in the registry, in insertion order."""
    return list(CLASSIFIERS.keys())

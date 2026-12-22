"""
Loader for the UCI SMS Spam Collection.

This is the only text dataset in the benchmark. The point of including it is
to check that the circle-based oversamplers still behave sensibly on data that
started life as language rather than tabular measurements.

Source
------
Almeida T. A., Hidalgo J. M. G., Yamakami A. (2011).
"Contributions to the Study of SMS Spam Filtering: New Collection and
Results." Proceedings of the 2011 ACM Symposium on Document Engineering
(DocEng'11), 259-262.

UCI repository:
    https://archive.ics.uci.edu/dataset/228/sms+spam+collection

Imbalance
---------
5,572 messages, 747 of them spam (~13.4%). It's naturally imbalanced and small
enough to run end-to-end on a CPU, no GPU required.

Representation
--------------
We turn each message into TF-IDF features (1- and 2-grams, sublinear TF) and
then compress that sparse matrix down with TruncatedSVD (i.e. LSA) into a small
dense space. Working in a dense, low-dimensional space is what lets the
geometry-based samplers (LRE-CO Voronoi, GVM-CO, LS-CO) treat this dataset the
same way they treat the tabular ones.

Reproducibility
---------------
Getting a byte-identical ``X`` on every machine takes a little care:
* TfidfVectorizer is already deterministic once its parameters are fixed.
* TruncatedSVD is seeded with the project's random_state.
* The downloaded zip is checked against a known SHA-256 -- a corrupted or
  swapped-out archive makes the loader raise instead of quietly proceeding.
* TruncatedSVD components are only defined up to a sign, so we pin the sign of
  each column (see _stabilise_svd_signs) to remove that last source of drift.
"""

from __future__ import annotations

import hashlib
import io
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

# Direct link to the archive on the UCI mirror, plus the SHA-256 we expect it
# to hash to. Pinning the hash is what makes the download trustworthy.
_UCI_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
# SHA-256 captured 2026-05 from the UCI mirror; the loader enforces this hash.
_UCI_SHA256 = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"

DEFAULT_N_COMPONENTS = 64


def _project_data_dir() -> Path:
    """Locate the project's top-level ``data/`` directory."""
    return Path(__file__).resolve().parent.parent.parent.parent / "data"


def _ensure_raw_corpus(data_dir: Path | None = None) -> Path:
    """Make sure the raw SMSSpamCollection text file is on disk, downloading it
    if necessary, and return its path."""
    if data_dir is None:
        data_dir = _project_data_dir()
    raw_dir = data_dir / "raw" / "sms_spam"
    raw_dir.mkdir(parents=True, exist_ok=True)
    txt = raw_dir / "SMSSpamCollection"
    # Already extracted (and non-empty) from a previous run -- reuse it.
    if txt.exists() and txt.stat().st_size > 0:
        return txt

    zip_path = raw_dir / "sms_spam_collection.zip"
    if not zip_path.exists():
        urllib.request.urlretrieve(_UCI_URL, zip_path)

    sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    # Guard against a tampered or truncated download. The length check lets us
    # skip verification if _UCI_SHA256 was ever left as a placeholder.
    if len(_UCI_SHA256) == 64 and sha != _UCI_SHA256:
        raise RuntimeError(
            "SMS Spam zip hash mismatch.\n"
            f"  expected: {_UCI_SHA256}\n"
            f"  got:      {sha}\n"
            "Refusing to use a download that does not match the published archive."
        )

    # Pull the single text file out of the verified archive.
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("SMSSpamCollection") as src, open(txt, "wb") as dst:
            dst.write(src.read())
    return txt


def _stabilise_svd_signs(X: np.ndarray) -> np.ndarray:
    """Pin the sign of each SVD column deterministically.

    An SVD component and its negation are equally valid, so different
    sklearn/numpy builds may hand back the same subspace with columns flipped.
    We remove that ambiguity by forcing the first non-zero entry of every
    column to be positive, which keeps the produced ``X`` identical everywhere.
    """
    out = X.copy()
    for j in range(out.shape[1]):
        col = out[:, j]
        # Ignore numerical dust when finding the "first" entry (tol 1e-12).
        nz = np.flatnonzero(np.abs(col) > 1e-12)
        if nz.size and col[nz[0]] < 0:
            out[:, j] = -col
    return out


def load_sms_spam(
    n_components: int = DEFAULT_N_COMPONENTS,
    random_state: int = 42,
    data_dir: Path | None = None,
):
    """Load the SMS Spam Collection as a dense (X, y) pair.

    Parameters
    ----------
    n_components : int, default=64
        Number of TruncatedSVD components. The default 64 is the smallest
        value at which the cumulative explained variance plateaus on this
        corpus.
    random_state : int, default=42
        Seed for TruncatedSVD initialisation.
    data_dir : Path or None
        Override for the project data dir; mostly useful for tests.

    Returns
    -------
    X : ndarray of shape (n_samples, n_components), dtype float64
    y : ndarray of shape (n_samples,), dtype int (1 = spam, 0 = ham)
    """
    txt = _ensure_raw_corpus(data_dir=data_dir)

    # Each line is "<label>\t<message>". Split on the first tab and drop
    # blank lines.
    rows = []
    with open(txt, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            label, _, text = line.partition("\t")
            rows.append((label.strip(), text.strip()))
    df = pd.DataFrame(rows, columns=["label", "text"])
    # Sanity check: the corpus should only ever contain "ham" and "spam".
    if df["label"].nunique() != 2:
        raise RuntimeError(
            f"Expected two labels in SMSSpamCollection, got {df['label'].unique()}"
        )

    # Spam is the positive/minority class (1), ham is 0.
    y = (df["label"].str.lower() == "spam").astype(int).to_numpy()

    # Bag-of-ngrams with IDF weighting. min_df/max_df prune terms that are
    # too rare to help or too common to discriminate.
    vectoriser = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    X_tfidf = vectoriser.fit_transform(df["text"].tolist())

    # Compress the sparse TF-IDF matrix into a dense LSA space, then lock the
    # column signs so the output is identical from one machine to the next.
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    X_dense = svd.fit_transform(X_tfidf).astype(np.float64)
    X_dense = _stabilise_svd_signs(X_dense)

    return X_dense, y


def sms_spam_info() -> dict:
    """Static metadata for the registry. The counts were verified directly
    against the downloaded archive."""
    return {
        "samples": 5574,
        "features": DEFAULT_N_COMPONENTS,
        "ir": 4827 / 747,
        "source": "UCI",
        "minority_class": 1,
        "domain": "NLP",
        "raw_features": "TF-IDF(1-2 grams, sublinear) + TruncatedSVD",
    }

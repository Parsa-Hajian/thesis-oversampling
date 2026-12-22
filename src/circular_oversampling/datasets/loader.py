"""
Loading utilities for the tabular benchmark datasets.

Most of the benchmark comes from KEEL and UCI, which between them ship three
file layouts we care about. This module hides those differences behind a
single ``load_dataset`` call and, when a file isn't on disk yet, tries to pull
it straight from KEEL.

Supported formats
-----------------
* ``.csv`` -- plain comma-separated values with a header row.
* ``.dat`` -- KEEL's own format (``@attribute`` / ``@data`` sections).
* ``.arff`` -- Weka ARFF (attribute declarations followed by a data section).

Directory layout
----------------
Everything lives under the project ``data/`` tree::

    data/
    ├── raw/            # original downloaded files
    └── processed/      # cleaned numpy arrays (optional cache)
"""

import logging
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent.parent.parent / "data"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_dataset(name, data_dir=None):
    """Load a dataset by name and hand back ``(X, y)`` as numpy arrays.

    For the tabular datasets we look under ``data_dir/raw/`` first, trying each
    of the known extensions (.dat, .csv, .arff) in turn. The one text dataset,
    ``"sms_spam"``, is a special case: it goes through its own loader, which
    downloads the (hash-verified) UCI archive and turns the messages into a
    deterministic TF-IDF + TruncatedSVD representation.

    Parameters
    ----------
    name : str
        Dataset name (without extension), e.g. ``"ecoli1"`` or ``"sms_spam"``.
    data_dir : str or Path or None, default=None
        Root data directory.  Defaults to ``<project>/data``.

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
    y : ndarray of shape (n_samples,)

    Raises
    ------
    FileNotFoundError
        If the dataset cannot be located.
    """
    # The text corpus has a completely different pipeline, so peel it off first.
    if name == "sms_spam":
        from src.circular_oversampling.datasets.sms_spam import load_sms_spam
        return load_sms_spam(
            data_dir=Path(data_dir) if data_dir is not None else None
        )

    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    raw_dir = data_dir / "raw"

    # Preferred location: data/raw/. Probe the extensions in order of how
    # common they are in this benchmark (KEEL .dat first).
    for ext in (".dat", ".csv", ".arff"):
        filepath = raw_dir / f"{name}{ext}"
        if filepath.exists():
            logger.info("Loading %s from %s", name, filepath)
            return _load_by_extension(filepath)

    # Fall back to the data dir itself, in case a file was dropped there directly.
    for ext in (".dat", ".csv", ".arff"):
        filepath = data_dir / f"{name}{ext}"
        if filepath.exists():
            logger.info("Loading %s from %s", name, filepath)
            return _load_by_extension(filepath)

    # Nothing on disk -- last resort is to fetch it from KEEL.
    try:
        filepath = download_dataset(name, dest_dir=raw_dir)
        return _load_by_extension(filepath)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Dataset '{name}' not found locally in {raw_dir} and could "
            f"not be downloaded from KEEL."
        )


def load_keel_dat(filepath):
    """Parse a KEEL ``.dat`` file into a feature matrix and label vector.

    A KEEL file has an ARFF-like header followed by the rows::

        @relation name
        @attribute attr1 real [min, max]
        @attribute class {negative, positive}
        @data
        0.72,0.49,...,negative
        ...

    We read the header to learn the attribute names and types, then parse the
    data section into a DataFrame.

    Parameters
    ----------
    filepath : str or Path
        Path to the ``.dat`` file.

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
        Feature matrix (float64).
    y : ndarray of shape (n_samples,)
        Binary labels encoded as 0 (majority) / 1 (minority).
    """
    filepath = Path(filepath)

    attribute_names = []
    attribute_types = []  # either the string "numeric" or a list of class labels
    data_lines = []
    in_data = False

    # errors="replace" keeps us alive on the occasional non-UTF8 byte in older
    # KEEL exports rather than blowing up mid-parse.
    with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()

            # Blank lines and % comments carry no information.
            if not line or line.startswith("%"):
                continue

            # Once we hit @data, everything that follows is a row.
            if line.lower().startswith("@data"):
                in_data = True
                continue

            if in_data:
                data_lines.append(line)
                continue

            # Header line: pull the attribute name and its type declaration.
            match = re.match(
                r"@[Aa]ttribute\s+(\S+)\s+(.*)", line
            )
            if match:
                attr_name = match.group(1)
                attr_type = match.group(2).strip()
                attribute_names.append(attr_name)

                if attr_type.lower() in ("real", "integer", "numeric"):
                    attribute_types.append("numeric")
                elif attr_type.startswith("{"):
                    # Nominal attribute: the braces hold the allowed labels.
                    labels = [
                        lbl.strip()
                        for lbl in attr_type.strip("{}").split(",")
                    ]
                    attribute_types.append(labels)
                else:
                    # Unknown declaration -- treat as numeric and let the later
                    # to_numeric coercion decide.
                    attribute_types.append("numeric")

    if not data_lines:
        raise ValueError(f"No data lines found in {filepath}.")

    rows = []
    for dl in data_lines:
        values = [v.strip() for v in dl.split(",")]
        rows.append(values)

    df = pd.DataFrame(rows, columns=attribute_names)

    # The target is normally the last attribute, but honour an explicit
    # "class"/"clase" column if the file names one.
    target_col = attribute_names[-1]
    for col in attribute_names:
        if col.lower() in ("class", "clase"):
            target_col = col
            break

    feature_cols = [c for c in attribute_names if c != target_col]
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").values.astype(
        np.float64
    )
    y_raw = df[target_col].values

    # "positive" -> 1, "negative" -> 0; for any other scheme the minority
    # class ends up as 1. See _encode_binary_labels for the full logic.
    y = _encode_binary_labels(y_raw, attribute_types[-1])

    # A few noisy files carry unparseable feature cells (now NaN). Drop those
    # rows so downstream code always sees clean floats.
    mask = ~np.isnan(X).any(axis=1)
    if not mask.all():
        n_dropped = (~mask).sum()
        logger.warning(
            "Dropped %d rows with NaN features from %s.", n_dropped, filepath
        )
        X, y = X[mask], y[mask]

    return X, y


def load_csv(filepath):
    """Load a plain CSV dataset, taking the last column as the target.

    Parameters
    ----------
    filepath : str or Path

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
    y : ndarray of shape (n_samples,)
    """
    filepath = Path(filepath)
    df = pd.read_csv(filepath)

    # Convention across the benchmark: features are all but the last column,
    # and the last column is the label.
    X = df.iloc[:, :-1].values.astype(np.float64)
    y_raw = df.iloc[:, -1].values
    y = _encode_binary_labels(y_raw)

    return X, y


def load_arff(filepath):
    """Load a Weka ARFF file.

    Structurally almost identical to the KEEL parser above -- numeric and
    nominal attributes are both handled, and the last attribute is the target.

    Parameters
    ----------
    filepath : str or Path

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
    y : ndarray of shape (n_samples,)
    """
    filepath = Path(filepath)

    attribute_names = []
    attribute_types = []
    data_lines = []
    in_data = False

    with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("%"):
                continue

            lower = line.lower()
            if lower.startswith("@data"):
                in_data = True
                continue

            if in_data:
                data_lines.append(line)
                continue

            if lower.startswith("@attribute"):
                # ARFF names may be quoted, hence the optional quote group.
                match = re.match(
                    r"@[Aa]ttribute\s+['\"]?(\S+?)['\"]?\s+(.*)", line
                )
                if match:
                    attribute_names.append(match.group(1))
                    attr_type = match.group(2).strip()
                    if attr_type.lower() in (
                        "real",
                        "integer",
                        "numeric",
                    ):
                        attribute_types.append("numeric")
                    elif attr_type.startswith("{"):
                        labels = [
                            lbl.strip()
                            for lbl in attr_type.strip("{}").split(",")
                        ]
                        attribute_types.append(labels)
                    else:
                        attribute_types.append("numeric")

    if not data_lines:
        raise ValueError(f"No data lines found in {filepath}.")

    rows = []
    for dl in data_lines:
        values = [v.strip() for v in dl.split(",")]
        rows.append(values)

    df = pd.DataFrame(rows, columns=attribute_names)
    # Unlike the KEEL parser we always take the last attribute as the target
    # here -- ARFF files in this benchmark don't use a named class column.
    target_col = attribute_names[-1]
    feature_cols = attribute_names[:-1]

    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").values.astype(
        np.float64
    )
    y_raw = df[target_col].values
    y = _encode_binary_labels(y_raw, attribute_types[-1])

    mask = ~np.isnan(X).any(axis=1)
    if not mask.all():
        n_dropped = (~mask).sum()
        logger.warning(
            "Dropped %d rows with NaN features from %s.", n_dropped, filepath
        )
        X, y = X[mask], y[mask]

    return X, y


def download_dataset(name, dest_dir=None):
    """Fetch a KEEL dataset from the web if we don't already have it locally.

    KEEL ships each dataset as a zip holding a single ``<name>.dat`` file. We
    download the zip, pull the .dat out of it, and clean up the archive.

    Parameters
    ----------
    name : str
    dest_dir : str or Path or None
        Destination directory.  Defaults to ``<project>/data/raw``.

    Returns
    -------
    filepath : Path
        Local path to the extracted .dat file.
    """
    import zipfile

    dest_dir = Path(dest_dir) if dest_dir is not None else DATA_DIR / "raw"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dat_path = dest_dir / f"{name}.dat"

    # Already downloaded on a previous run -- nothing to do.
    if dat_path.exists():
        logger.info("Dataset '%s' already exists at %s.", name, dat_path)
        return dat_path

    zip_path = dest_dir / f"{name}.zip"
    # KEEL splits its catalogue across two directories: the imbalanced sets
    # (e.g. ecoli1) live under /imbalanced, the general classification ones
    # (e.g. heart, ionosphere) under /classification. We don't know which a
    # given name belongs to, so try both and keep the first zip that opens.
    candidate_urls = [
        f"https://sci2s.ugr.es/keel/dataset/data/imbalanced/{name}.zip",
        f"https://sci2s.ugr.es/keel/dataset/data/classification/{name}.zip",
    ]
    last_err = None
    success = False
    for zip_url in candidate_urls:
        try:
            urllib.request.urlretrieve(zip_url, zip_path)
            # A wrong URL often still returns *something* (an HTML 404 page),
            # so verify the download is a real, intact zip before trusting it.
            with zipfile.ZipFile(zip_path) as _check:
                _check.testzip()
            logger.info("Downloaded %s from %s", name, zip_url)
            success = True
            break
        except (zipfile.BadZipFile, Exception) as exc:  # noqa: BLE001
            # Remember the failure and bin the bad file before trying the next URL.
            last_err = exc
            try:
                zip_path.unlink()
            except OSError:
                pass
    if not success:
        raise FileNotFoundError(
            f"Could not download a valid zip for '{name}'. Last error: {last_err}"
        )

    try:
        with zipfile.ZipFile(zip_path) as zf:
            members = zf.namelist()
            target = f"{name}.dat"
            if target not in members:
                # A handful of archives capitalise the filename differently,
                # so fall back to a case-insensitive lookup before giving up.
                lower = {m.lower(): m for m in members}
                if target.lower() not in lower:
                    raise FileNotFoundError(
                        f"{target} not found in {zip_path} (contents: {members})"
                    )
                target = lower[target.lower()]
            with zf.open(target) as src, open(dat_path, "wb") as dst:
                dst.write(src.read())
    finally:
        # Always remove the zip -- we only wanted the .dat inside it.
        try:
            zip_path.unlink()
        except OSError:
            pass

    logger.info("Saved %s.", dat_path)
    return dat_path


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_by_extension(filepath):
    """Dispatch to the appropriate loader based on file extension."""
    filepath = Path(filepath)
    ext = filepath.suffix.lower()

    if ext == ".dat":
        return load_keel_dat(filepath)
    elif ext == ".csv":
        return load_csv(filepath)
    elif ext == ".arff":
        return load_arff(filepath)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")


def _encode_binary_labels(y_raw, label_spec=None):
    """Collapse whatever the file used for labels into clean 0/1 integers.

    The datasets don't agree on how they name classes, so we try a few
    strategies in decreasing order of confidence:

    * Numeric labels are cast directly (0/1 as-is, otherwise smaller value -> 0).
    * KEEL/ARFF nominal declarations put "positive" at 1 and "negative" at 0.
    * As a last resort we assume the rarer of the two classes is the minority
      and give it label 1.

    Parameters
    ----------
    y_raw : ndarray of shape (n_samples,)
        Raw label values (strings or numbers).
    label_spec : list[str] or str or None
        Optional label specification from the file header.

    Returns
    -------
    y : ndarray of shape (n_samples,) with dtype int
    """
    # Numbers are the easy case, so try that interpretation first.
    try:
        y_numeric = pd.to_numeric(pd.Series(y_raw), errors="raise")
        unique_vals = sorted(y_numeric.unique())
        if set(unique_vals).issubset({0, 1}):
            # Already 0/1 -- just fix the dtype.
            return y_numeric.values.astype(int)
        if len(unique_vals) == 2:
            # Two arbitrary numeric codes: treat the smaller as majority (0).
            mapping = {unique_vals[0]: 0, unique_vals[1]: 1}
            return y_numeric.map(mapping).values.astype(int)
    except (ValueError, TypeError):
        # Not numeric -- fall through to the string-based logic.
        pass

    # Normalise strings to lowercase so comparisons are case-insensitive.
    y_str = np.array([str(v).strip().lower() for v in y_raw])
    unique_labels = np.unique(y_str)

    # The KEEL convention: explicit positive/negative labels.
    if "positive" in unique_labels and "negative" in unique_labels:
        return np.where(y_str == "positive", 1, 0).astype(int)

    # No literal positive/negative, but the header may still tell us which
    # nominal value is the positive class.
    if isinstance(label_spec, list) and len(label_spec) == 2:
        for i, lbl in enumerate(label_spec):
            if "positive" in lbl.lower():
                pos_label = lbl.strip().lower()
                return np.where(y_str == pos_label, 1, 0).astype(int)

    # Nothing named a positive class, so infer it: rarest class becomes 1.
    if len(unique_labels) == 2:
        counts = {lbl: np.sum(y_str == lbl) for lbl in unique_labels}
        minority = min(counts, key=counts.get)
        return np.where(y_str == minority, 1, 0).astype(int)

    # More (or fewer) than two classes -- this loader only does binary problems.
    raise ValueError(
        f"Cannot encode labels into binary. Found {len(unique_labels)} "
        f"unique labels: {unique_labels}"
    )

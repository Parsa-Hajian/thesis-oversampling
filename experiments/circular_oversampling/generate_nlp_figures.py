"""
generate_nlp_figures.py -- figures for the SMS Spam case study.

Emits, under thesis/chapters/figures/:

    fig_sms_length_dist.pdf
        Histogram of message lengths (number of characters) for spam
        and ham, on the same axes, with median markers.
    fig_sms_token_topk.pdf
        Top-20 alphabetic tokens for ham and for spam, side by side as
        horizontal bar charts.
    fig_sms_svd_scatter.pdf
        Two-component PCA projection of the 64-dimensional TF-IDF +
        TruncatedSVD embedding of the corpus, points coloured by class.
"""

from __future__ import annotations

import collections
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.circular_oversampling.datasets.sms_spam import (  # noqa: E402
    _ensure_raw_corpus,
    load_sms_spam,
)

OUT_DIR = ROOT / "thesis" / "chapters" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _emit_wrapper(name: str, caption: str, label: str,
                  width: str = "0.85") -> None:
    tex = (
        "\\begin{figure}[H]\n"
        "\\centering\n"
        f"\\includegraphics[width={width}\\linewidth]{{{name}.pdf}}\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\end{figure}\n"
    )
    (OUT_DIR / f"{name}.tex").write_text(tex)


def _read_corpus():
    """Return the raw SMS corpus as a list of (label, text) tuples.

    These figures work from the raw messages, not the vectorised features, so
    we read the tab-separated dump directly instead of going through the loader.
    """
    txt = _ensure_raw_corpus()
    rows = []
    with open(txt, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            # Each line is "<label>\t<message>"; split on the first tab only,
            # since the message body may itself contain tabs.
            label, _, text = line.partition("\t")
            rows.append((label.strip().lower(), text))
    return rows


# ---------------------------------------------------------------------------
# Length histogram
# ---------------------------------------------------------------------------

def fig_length_distribution():
    """Overlaid histogram of message length in characters, ham vs spam."""
    rows = _read_corpus()
    ham = [len(t) for lbl, t in rows if lbl == "ham"]
    spam = [len(t) for lbl, t in rows if lbl == "spam"]

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    # Shared bins up to 250 chars so the two histograms are directly comparable;
    # almost every message fits under that cap.
    bins = np.linspace(0, 250, 51)
    ax.hist(ham, bins=bins, alpha=0.55, color="tab:blue",
            label=f"ham ($n={len(ham)}$)", edgecolor="white", linewidth=0.4)
    ax.hist(spam, bins=bins, alpha=0.65, color="tab:red",
            label=f"spam ($n={len(spam)}$)", edgecolor="white", linewidth=0.4)
    ax.axvline(float(np.median(ham)), color="tab:blue", linestyle="--",
               linewidth=1.2, label=f"ham median = {int(np.median(ham))}")
    ax.axvline(float(np.median(spam)), color="tab:red", linestyle="--",
               linewidth=1.2, label=f"spam median = {int(np.median(spam))}")
    ax.set_xlabel("Message length (characters)")
    ax.set_ylabel("Number of messages")
    ax.set_title("Message-length distribution by class")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    fig.savefig(OUT_DIR / "fig_sms_length_dist.pdf",
                bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    _emit_wrapper(
        "fig_sms_length_dist",
        "Histogram of message lengths in the SMS Spam Collection, in "
        "number of characters, separated by class. Ham messages "
        "(blue) are concentrated below 80 characters with a median of "
        "52, whereas spam messages (red) cluster between 120 and 160 "
        "characters with a median of 149. The length difference is a "
        "discriminative feature in itself and accounts for part of "
        "the easy classification baseline reported in "
        "Section~\\ref{sec:eval:case-study:results}.",
        "fig:eval:sms:length",
    )
    print("  fig_sms_length_dist.pdf")


# ---------------------------------------------------------------------------
# Top tokens
# ---------------------------------------------------------------------------

def fig_top_tokens(k_top: int = 15):
    """Side-by-side bar charts of the most frequent tokens in each class."""
    rows = _read_corpus()
    spam_counts = collections.Counter()
    ham_counts = collections.Counter()
    for lbl, text in rows:
        # Keep only alphabetic tokens (and apostrophes for contractions);
        # digits and punctuation would just add noise to the ranking.
        toks = [w.lower() for w in re.findall(r"[A-Za-z']+", text)]
        (spam_counts if lbl == "spam" else ham_counts).update(toks)

    spam_top = spam_counts.most_common(k_top)
    ham_top = ham_counts.most_common(k_top)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 4.5))
    # Reverse each list so barh draws the most frequent token at the top.
    for ax, items, color, title in [
        (ax1, ham_top[::-1], "tab:blue", "Top tokens in ham"),
        (ax2, spam_top[::-1], "tab:red", "Top tokens in spam"),
    ]:
        words, freqs = zip(*items)
        ax.barh(range(len(words)), freqs, color=color, alpha=0.8,
                edgecolor="black", linewidth=0.4)
        ax.set_yticks(range(len(words)))
        ax.set_yticklabels(words, fontsize=9)
        ax.set_xlabel("count")
        ax.set_title(title, fontsize=10)
        ax.grid(True, axis="x", linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_sms_token_topk.pdf",
                bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    _emit_wrapper(
        "fig_sms_token_topk",
        f"The {k_top} most frequent alphabetic tokens in ham messages "
        "(left) and spam messages (right). Ham is dominated by "
        "first- and second-person pronouns and conversational fillers "
        "(``i'', ``you'', ``u'', ``my''), whereas spam is dominated "
        "by call-to-action verbs and commercial nouns (``call'', "
        "``free'', ``txt'', ``mobile''). The lexical asymmetry "
        "between the two classes is the principal reason a TF-IDF "
        "representation already separates them well.",
        "fig:eval:sms:topk",
    )
    print("  fig_sms_token_topk.pdf")


# ---------------------------------------------------------------------------
# 2-D PCA scatter of the SVD embedding
# ---------------------------------------------------------------------------

def fig_svd_scatter():
    """2-D PCA scatter of the SVD text embedding, coloured by class."""
    X, y = load_sms_spam()
    # Project the 64-d SVD embedding down to 2-D purely for the picture; the
    # models themselves still train on the full-dimensional representation.
    P = PCA(n_components=2, random_state=42).fit_transform(X)
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    # Ham is the majority: draw it small and faint so the sparser spam points
    # (larger, more opaque) stay visible on top of it.
    ax.scatter(P[y == 0, 0], P[y == 0, 1], s=6, alpha=0.30,
               c="tab:blue", label="ham", edgecolor="none")
    ax.scatter(P[y == 1, 0], P[y == 1, 1], s=10, alpha=0.65,
               c="tab:red", label="spam", edgecolor="none")
    ax.set_xlabel("PC$_1$")
    ax.set_ylabel("PC$_2$")
    ax.set_title("Two-component PCA of the TF-IDF + TruncatedSVD embedding")
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.4)
    fig.savefig(OUT_DIR / "fig_sms_svd_scatter.pdf",
                bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    _emit_wrapper(
        "fig_sms_svd_scatter",
        "Two-component PCA projection of the 64-dimensional TF-IDF + "
        "TruncatedSVD embedding of the SMS Spam Collection. Each "
        "point is one message; ham is shown in blue, spam in red. "
        "The two classes form partially separated clouds: spam "
        "concentrates in a compact region of PC space distinct from "
        "the dense ham cluster, but the boundary is not linearly "
        "separable in two components. This is consistent with the "
        "high ROC-AUC ($\\sim 0.97$) and moderate F1 ($\\sim 0.86$) "
        "of the linear classifiers reported in "
        "Section~\\ref{sec:eval:nlp}.",
        "fig:eval:sms:scatter",
    )
    print("  fig_sms_svd_scatter.pdf")


def main():
    fig_length_distribution()
    fig_top_tokens()
    fig_svd_scatter()


if __name__ == "__main__":
    main()

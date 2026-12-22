# Circular Oversampling and Geometry-Preserving Seed Selection

**Master's Thesis, Università degli Studi di Milano, 2024–2025**

**Author:** Parsa Hajiannejad

---

## Overview

Class imbalance degrades binary classifiers in exactly the domains where
mistakes are most costly (medical screening, fraud detection, intrusion
detection, spam filtering). The dominant remedy, SMOTE, interpolates new
minority samples along a one-dimensional line segment between randomly
chosen seeds, without regard to the geometry of the minority class.

This thesis develops **GVM-CO**, a circle-based oversampler that replaces
the SMOTE line segment with a **disk** and biases each synthetic point
toward the local concentration of the minority class through an
**inverse-square gravity field**, with the angular spread set by a
**Von Mises** factor. It is evaluated on the fourteen imbalanced binary
benchmarks of the KEEL repository and on the UCI SMS Spam Collection
(5,574 messages, 747 spam, imbalance ratio ≈ 6.5), with seven classifiers
and five-fold stratified cross-validation.

## Honest summary of findings

The contribution is a precise, reproducible characterisation of *where
geometry-aware oversampling helps and where it does not* — not a claim of
dominance over the SMOTE family.

| Question | Result |
|----------|--------|
| Does the disk + gravity-biased Von Mises construction (GVM-CO) beat SMOTE on the 14 tabular benchmarks? | **No measurable difference.** Mean F1 of SMOTE, Borderline-SMOTE, Circular-SMOTE and GVM-CO differ by at most ≈ 0.012; the Friedman test does not separate the methods on F1 (*p* = 0.15). Best single baseline F1 = 0.718. |
| Do the recall-sensitive metrics separate the methods? | Friedman **rejects** on G-mean (*p* = 4.3e-4) and balanced accuracy (*p* = 5.3e-4), but the Nemenyi post-hoc attributes this to *whether* you oversample — the no-oversampling baseline ranks far below the pack — **not** to *which* oversampler is used; among oversamplers the differences are statistically indistinguishable. |
| Does oversampling help on SMS Spam (IR ≈ 6.5)? | **No.** The no-oversampling baseline scores best on F1 (0.966). The strongest proposed variant is GVM-CO (local, DANGER), competitive with SMOTE but not beating no-oversampling. |

Every number above is produced by the scripts in `experiments/` and traces
to a CSV in `results/tables/`; the thesis reads those CSVs into
`thesis/build/auto_macros.tex`, so the PDF and the code never disagree.

## Repository structure

```
thesis-oversampling/
├── README.md
├── requirements.txt
├── configs/
│   └── experiment.yaml                # Datasets × methods × classifiers matrix
│
├── thesis/                            # LaTeX thesis (5 chapters + bibliography)
│   ├── main.tex                       # Master file
│   ├── main.pdf                       # Compiled thesis
│   ├── main.bbl                       # Pre-built bibliography
│   ├── references.bib
│   ├── chapters/
│   │   ├── 00_abstract.tex
│   │   ├── 01_introduction.tex
│   │   ├── 02_related_works.tex
│   │   ├── 03_methodology.tex         # The GVM-CO oversampler
│   │   ├── 04_evaluation.tex
│   │   ├── 05_conclusions.tex
│   │   ├── tables/                    # Auto-generated booktabs fragments
│   │   └── figures/                   # Method figures + Nemenyi CD diagrams
│   └── build/
│       └── auto_macros.tex            # Auto-generated macro for every numeric claim
│
├── src/circular_oversampling/         # Implementation
│   ├── core/                          # gravity_vonmises.py (GVM-CO) + circular_smote.py
│   ├── seed_selection/                # Seed rules and selectors
│   ├── evaluation/                    # Classifiers, cross-validation, metrics, tests
│   ├── datasets/                      # Registry + KEEL loader + SMS-Spam loader
│   ├── preprocessing/                 # PCA projection, denoising, clustering
│   ├── comparison/                    # SMOTE-family baselines (imbalanced-learn)
│   ├── visualization/
│   └── utils/                         # Geometry (vMF-in-ball), helpers
│
├── experiments/circular_oversampling/
│   ├── run_all.py                     # Full benchmark → results/tables/full_results.csv
│   ├── run_single.py                  # One dataset / method / classifier
│   ├── run_ablations.py               # Hyperparameter / denoising / timing ablations
│   ├── ablation_pca.py                # PCA-2D vs native-space ablation
│   ├── run_seed_quality.py            # Seed-rule benchmark
│   ├── generate_figures.py            # Method + result figures
│   ├── generate_nlp_figures.py        # SMS-Spam EDA figures
│   ├── generate_cd_diagrams.py        # Nemenyi critical-difference diagrams (TikZ)
│   └── populate_latex.py              # CSVs → auto_macros.tex + LaTeX table fragments
│
├── data/                              # Dataset loaders (raw files cached on first run)
├── results/tables/                    # All result CSVs (full_results.csv is canonical)
├── figures/circular_oversampling/     # Generated figures
└── tests/                             # Unit tests
```

## Reproducing the thesis from scratch

```bash
# 1. install dependencies
pip install -r requirements.txt

# 2. produce all result CSVs (downloads the KEEL + SMS-Spam data on first run)
python experiments/circular_oversampling/run_all.py           # full benchmark (~30 min)
python experiments/circular_oversampling/run_ablations.py     # ablations
python experiments/circular_oversampling/run_seed_quality.py  # seed-rule benchmark

# 3. turn the CSVs into LaTeX tables, macros, and figures
python experiments/circular_oversampling/generate_cd_diagrams.py
python experiments/circular_oversampling/populate_latex.py

# 4. compile the thesis
cd thesis
pdflatex main && biber main && pdflatex main && pdflatex main
```

All `random_state` seeds are fixed, so a clean clone followed by these
commands reproduces every number in the PDF.

## License

Submitted as a Master's thesis. Code is available for academic use.

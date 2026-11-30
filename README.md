# Breast Cancer ML Projects (PyTorch)

Two small learning projects that use PyTorch on breast cancer data. They were my first end-to-end machine learning projects, built to practice the full workflow: data loading and cleaning, labels, training loops, evaluation, and structured experiments.

This is a learning project, not a clinical tool.

## Contents

| File | What it is |
|---|---|
| `breast_cancer_ML_classifier.py` | Project 1: benign vs. malignant classifier on the Wisconsin breast cancer dataset |
| `breast_cancer_receptor_status.py` | Project 2: predicting ER status of TCGA breast tumors from gene expression |
| `drop_combinations.csv` | Results of the gene-removal experiment in Project 2 (126 runs) |

## Project 1: Wisconsin breast cancer classifier

**Question:** can a small neural network tell benign from malignant tumors using 30 measurements of cell nuclei?

**Data:** `load_breast_cancer` from scikit-learn (569 samples, 30 features; 212 malignant, 357 benign). The data is written to a SQLite database and read back, as practice with SQL.

**Method:**
- 80/20 stratified train/test split (`random_state=42`)
- `StandardScaler`, fitted on the training set only
- Two models: logistic regression (a single `nn.Linear`) and an MLP (30 → 16 → 1, ReLU)
- `BCEWithLogitsLoss`, SGD with learning rate 0.1, full-batch training

**Results (test set, 114 samples):**

| Model | Epochs | Train acc. | Test acc. | Confusion matrix (rows: true malignant, benign) |
|---|---|---|---|---|
| Logistic regression | 100 | 0.976 | 0.947 | [[39, 3], [3, 69]] |
| MLP (513 parameters) | 500 | 0.989 | 0.974 | [[41, 1], [2, 70]] |

These two runs used different numbers of epochs, so they are not a matched comparison, and I haven't repeated the comparison with the same settings. With 114 test samples, a gap of one or two predictions is within noise. The classes are close to linearly separable, so I would not expect the MLP to be much better.

## Project 2: Predicting ER status from gene expression (TCGA-BRCA)

**Question:** how well does the expression of a few genes predict whether a breast tumor is estrogen receptor (ER) positive, and which genes carry the signal?

**Data:**
- Expression: TCGA breast cancer, PanCancer Atlas (`brca_tcga_pan_can_atlas_2018`, `data_mrna_seq_v2_rsem.txt`), from cBioPortal
- ER labels: TCGA breast cancer, legacy study (`brca_tcga`, `data_clinical_patient.txt`, column `ER_STATUS_BY_IHC`), because the PanCancer Atlas clinical files do not include receptor status
- The two are matched on the 12-character patient ID (e.g. `TCGA-3C-AAAU`)

**Preparation:**
- Kept only tumors with a clear Positive or Negative ER result (dropped `[Not Available]` and `Indeterminate`)
- 1,031 tumors have both expression data and an ER label: 794 ER-positive and 237 ER-negative (77% positive, so always guessing "positive" scores about 0.77 accuracy)
- Features: 7 genes (ESR1, PGR, ERBB2, TP53, BRCA1, BRCA2, PTEN), log2(x + 1) transformed and standardized
- Model: MLP (n_features → 16 → 1), 500 epochs, same loss and optimizer as Project 1

**Experiment:** trained the model on every subset of the 7 genes (126 runs where at least one gene is removed, plus the full model), with a fixed seed and split. Full results are in `drop_combinations.csv`.

**Main results (test set: 207 tumors, 48 ER-negative):**

| Genes used | Test acc. | ER-negative caught | ER-positive caught |
|---|---|---|---|
| All 7 genes | 0.923 | 0.854 (41/48) | 0.943 |
| ESR1 alone | 0.923 | 0.854 (41/48) | 0.943 |
| All except ESR1 | 0.870 | 0.604 (29/48) | 0.950 |
| PGR alone | 0.855 | 0.625 (30/48) | 0.925 |
| BRCA2 alone | 0.778 | 0.042 (2/48) | 1.000 |

**What this shows:**
- ESR1 alone predicts the label about as well as all 7 genes together. This is expected, since ER status is measured by staining for the protein that ESR1 codes for, so the experiment mainly confirms the pipeline works.
- PGR is the next-best single gene. It is switched on by estrogen signaling, so it is a downstream readout of ER activity.
- Models that rely on the weaker genes (BRCA1, BRCA2, TP53, PTEN) collapse toward predicting "ER-positive" for almost every tumor. Their accuracy (about 0.78) is barely above the 0.77 baseline, while they catch almost none of the ER-negative tumors.

## What I learned

- **Class imbalance makes accuracy misleading.** Per-class results (here, the fraction of ER-negative tumors caught) show when a model is just guessing the majority class.
- **Real data needs wrangling.** Different files, different ID formats, missing labels, and raw expression values spanning orders of magnitude.
- **Redundant features hide each other.** Removing a single gene can understate its importance if another gene carries the same signal.
- **Small test sets are noisy.** With only 48 ER-negative test tumors, one tumor is about 2 percentage points of the ER-negative rate, so differences of one or two tumors are not meaningful.

## Limitations

- Results come from one train/test split and one random seed. A difference of one or two tumors between runs (for example the top rows of `drop_combinations.csv`) is noise.
- The test set has only 48 ER-negative tumors, so the ER-negative rates carry roughly ±10 percentage points of uncertainty.
- The labels come from protein staining (IHC) and the features are mRNA levels, so some disagreements may be differences between the two measurements, not model errors.
- Expression and labels come from two versions of the same TCGA study, matched by patient ID.
- No external validation on a different cohort.

## Possible next steps

- Add AUC and choose the decision threshold on a validation set instead of using 0.5
- Repeat key comparisons across several seeds or with cross-validation
- Use the top ~500 most variable genes with ESR1 removed, to see whether the rest of the transcriptome can recover ER status
- Predict HER2 or PR status with the same pipeline

## How to run

**Requirements:** Python 3, `torch`, `scikit-learn`, `pandas`, `numpy`

```
pip install torch scikit-learn pandas numpy
```

**Project 1:**

```
python breast_cancer_ML_classifier.py
```

**Project 2:** download the two TCGA studies into the project folder first (the data is not included in this repo):

```
curl -O http://download.cbioportal.org/brca_tcga_pan_can_atlas_2018.tar.gz
curl -O http://download.cbioportal.org/brca_tcga.tar.gz
tar -xzf brca_tcga_pan_can_atlas_2018.tar.gz
tar -xzf brca_tcga.tar.gz
python breast_cancer_receptor_status.py
```

Run the scripts from the project folder, because the data paths are relative. The Project 2 script ends by running the full set of gene-removal experiments, so comment out that block at the bottom if you only want a single run.

## Data sources

- Wisconsin Diagnostic Breast Cancer dataset, via scikit-learn
- TCGA breast invasive carcinoma (BRCA), via [cBioPortal](https://www.cbioportal.org)

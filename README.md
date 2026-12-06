# Breast Cancer Diagnosis Classifier

A simple machine learning model in Python and scikit-learn that predicts whether a breast tumour is **malignant** (1) or **benign** (0) from 30 measurements of cell nuclei taken from a biopsy image.

It is based on a sample Naive Bayes spam classifier and compares two models: **Gaussian Naive Bayes** and **Logistic Regression**.

## Results

Tested on 114 patients not used for training (80/20 split).

| Model | Accuracy | Precision | Recall | Missed cancers | False alarms |
|---|---|---|---|---|---|
| Logistic Regression | 96.5% | 97.5% | 92.9% | 3 | 1 |
| Naive Bayes | 93.9% | 100% | 83.3% | 7 | 0 |

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python breast_cancer_classifier.py
```

## Files

- `breast_cancer_classifier.py` - the model code
- `breast_cancer_dataset.csv` - the dataset (569 patients, 30 features, `diagnosis` column)
- `requirements.txt` - libraries needed

## Dataset

Wolberg, W., Mangasarian, O., Street, N. and Street, W. (1993) *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B (CC BY 4.0).

## Limitations

Small dataset from one hospital in the 1990s, with no demographic information. For learning purposes only, not for medical use.

# Hepatitis C Prediction

An interactive research tool that trains a model to classify clinical and laboratory
data as Blood Donor, Suspect Blood Donor, Hepatitis, Fibrosis, or Cirrhosis.

**For research and education only.** This is not a validated medical device and
must not be used for diagnosis, treatment, or blood-donation decisions. Predictions
and model scores are not clinical assessments or calibrated risks. Consult qualified
health professionals and independently validate any model on the intended population.

## Run

Python 3.12 is supported. From the repository directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Upload a labeled CSV and select **Train and evaluate**. Review the class distribution,
held-out metrics, per-class report, and confusion matrix, then enter a patient's
measurements to see a prediction and model scores. The training data and model remain
in the active server session and are not intentionally saved to disk; uploading a
different file clears the model. Only use data you are authorized to process, and
secure the server and connection before handling sensitive information.

## Data format

The app accepts the [UCI HCV data](https://archive.ics.uci.edu/dataset/571/hcv+data)
CSV format or a CSV with the same columns:

`Category, Age, Sex, ALB, ALP, ALT, AST, BIL, CHE, CHOL, CREA, GGT, PROT`

`Category` must contain all five classes with at least two rows each. Both the UCI
labels (e.g. `0=Blood Donor`, `0s=suspect Blood Donor`, `1=Hepatitis`,
`2=Fibrosis`, `3=Cirrhosis`) and the plain class names are supported. Sex may be
`m`, `f`, `male`, `female`, or missing. Numerical values must be non-negative and
finite; missing feature values are allowed. Additional columns, including row IDs,
are ignored. Use the same units as the UCI data: age in years; ALB and PROT in g/L;
ALP, ALT, AST and GGT in U/L; BIL and CREA in µmol/L; CHE in kU/L; CHOL in mmol/L.

The app holds out approximately 20% of each category (at least one row) for testing.
Median numeric imputation, most-frequent sex imputation, and one-hot encoding are
fitted **only on training rows**, followed by a class-weighted random forest.
Patient predictions use this same fitted pipeline. Missing patient inputs are imputed;
age and at least one lab measurement are required. A small or imbalanced holdout can
produce unstable and overly optimistic metrics; this single split is not external
validation. Training fails if a feature has no observed values in the training split.

## Tests

```bash
python -m unittest -v
```

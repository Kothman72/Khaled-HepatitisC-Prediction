# Khaled-HepatitisC-Prediction

A beginner-friendly machine learning project that predicts the diagnosis category of a patient from routine blood test results. It covers the full workflow: exploring data, avoiding common mistakes, training and evaluating a model, saving it, and serving it in a small web app.

> **Not medical advice.** This project is a learning exercise and a screening aid. Results must be confirmed by a clinician.

## What the model predicts

Each patient is placed in one of five categories:

| Code | Category | Patients in dataset |
|---|---|---|
| 0 | Blood Donor | 533 |
| 1 | Suspect Blood Donor | 7 |
| 2 | Hepatitis | 24 |
| 3 | Fibrosis | 21 |
| 4 | Cirrhosis | 30 |

The inputs are 12 features: `Age`, `Sex`, and laboratory values `ALB`, `ALP`, `ALT`, `AST`, `BIL`, `CHE`, `CHOL`, `CREA`, `GGT`, `PROT`.

The data comes from the UCI Hepatitis C dataset (also on Kaggle as `fedesoriano/hepatitis-c-dataset`), with 615 patients.

## Learning goals

This project shows several ideas that matter in real machine learning work.

### 1. Class imbalance makes accuracy misleading
Most patients are blood donors. A model that always predicts "Blood Donor" still gets about 87% accuracy. That's why this project reports **precision**, **recall** and **macro F1** as well. *Macro* averages each class equally, so the rare categories count as much as the common one.

- **Precision:** of the patients predicted as a category, how many truly have it.
- **Recall:** of the patients who truly have a category, how many the model finds.
- **F1:** the balance between precision and recall.

### 2. Data leakage
The original notebook filled in missing values *before* splitting the data into training and test sets. The test set then influenced the training data, which inflates the results. In this project, all preprocessing lives inside a scikit-learn `Pipeline`, so it is fitted only on training data.

### 3. Overfitting
A model that memorises its training data scores very high on that data and much lower on new data. Unrestricted decision trees reached a training F1 near 1.0 here. The final model limits tree depth and minimum leaf size, and the notebook compares training and cross-validation scores to check the gap.

### 4. Cross-validation
Splitting the data once can give lucky or unlucky numbers, especially with only 4 to 6 test patients in some categories. Repeated stratified k-fold cross-validation trains and tests on many different splits and reports an average with a spread.

### 5. Pipelines and deployment
`hcv_pipeline.py` defines the feature engineering, imputation and model in one object. Saving that object means the app applies exactly the same steps as the notebook, with no manual preprocessing.

## Results

Measured on a held-out 20% test split (123 patients), using the saved model:

| Metric | Value |
|---|---|
| Accuracy | 0.94 |
| Macro precision | 0.72 |
| Macro recall | 0.83 |
| Macro F1 | 0.72 |

Five-fold × three-repeat cross-validation on all 615 patients gives a macro F1 of about **0.70 ± 0.10**. The rare categories have very few examples, so individual per-class scores (especially "Suspect Blood Donor", with only one test patient) are unstable. Treat the numbers as a realistic baseline, not a precise measurement.

The original notebook reported XGBoost at 95% accuracy. That number mostly reflects the large Blood Donor group and used the leaky preprocessing described above.

## Project structure

```
Khaled-HepatitisC-Prediction/
├── app.py                              # Streamlit web app
├── hcv_pipeline.py                     # Shared feature engineering, model and loader
├── khaled-hepatitisc-prediction.ipynb  # Notebook: exploration, comparison, training, saving
├── requirements.txt                    # Python dependencies
├── data/
│   └── hcvdat0.csv                     # UCI dataset (615 rows)
└── model/
    ├── hcv_pipeline.joblib             # Trained pipeline used by the app
    └── model_metadata.json             # Features, class names and metrics
```

## Getting started

Requires Python 3.10 or newer.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. Install the dependencies
pip install -r requirements.txt

# 3. Start the app (from the project folder)
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`. Enter a patient's values and click **Predict** to see the predicted category and the probability for each category.

If `model/hcv_pipeline.joblib` is missing, the app tells you to run the notebook first.

## Retraining the model

Open `khaled-hepatitisc-prediction.ipynb` (for example on Kaggle or Google Colab). The new section at the end:

1. Loads the data and checks for missing values.
2. Compares candidate models with cross-validation.
3. Tunes the Extra Trees settings with a grid search.
4. Evaluates on a held-out test set and checks for overfitting.
5. Refits on all patients and saves the result to `model/`.

To use a notebook-trained model in the app, copy the new `model/` files into this project folder and restart the app.

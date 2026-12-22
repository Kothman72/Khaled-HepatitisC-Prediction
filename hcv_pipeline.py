"""Shared preprocessing, model construction and loading for the Hepatitis C pipeline.

The notebook trains and saves the pipeline; app.py loads it for predictions.
Keeping the custom transformer in this module lets joblib unpickle the model
from any entry point.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "model"
MODEL_PATH = MODEL_DIR / "hcv_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
DATA_PATH = PROJECT_DIR / "data" / "hcvdat0.csv"

FEATURES = ["Age", "Sex", "ALB", "ALP", "ALT", "AST", "BIL", "CHE", "CHOL", "CREA", "GGT", "PROT"]

# Raw "Category" strings from the dataset -> integer class codes.
RAW_TO_CODE = {
    "0=Blood Donor": 0,
    "0s=suspect Blood Donor": 1,
    "1=Hepatitis": 2,
    "2=Fibrosis": 3,
    "3=Cirrhosis": 4,
}
CLASS_LABELS = {
    0: "Blood Donor",
    1: "Suspect Blood Donor",
    2: "Hepatitis",
    3: "Fibrosis",
    4: "Cirrhosis",
}


class HCVFeatureEngineer(BaseEstimator, TransformerMixin):
    """Encodes Sex as 0/1 and adds the AST/ALT ratio (De Ritis ratio)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=FEATURES) if not isinstance(X, pd.DataFrame) else X[FEATURES].copy()
        X["Sex"] = X["Sex"].replace({"m": 0, "f": 1, "M": 0, "F": 1}).astype(float)
        # ALT of 0 would give an infinite ratio; treat it as missing so the imputer fills it.
        X["AST_ALT_ratio"] = X["AST"] / X["ALT"].where(X["ALT"] > 0)
        return X


def build_pipeline(random_state=42):
    """Untrained pipeline with the hyperparameters selected in the notebook."""
    return Pipeline(
        [
            ("features", HCVFeatureEngineer()),
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                ExtraTreesClassifier(
                    n_estimators=300,
                    max_depth=6,
                    min_samples_leaf=5,
                    max_features="sqrt",
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def load_pipeline():
    """Load the trained pipeline saved by the notebook."""
    return joblib.load(MODEL_PATH)

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC_FEATURES = [
    "Age", "ALB", "ALP", "ALT", "AST", "BIL", "CHE", "CHOL", "CREA", "GGT", "PROT"
]
FEATURES = ["Age", "Sex", *NUMERIC_FEATURES[1:]]
CLASSES = ["Blood Donor", "Suspect Blood Donor", "Hepatitis", "Fibrosis", "Cirrhosis"]
LABELS = {
    **{name.casefold(): name for name in CLASSES},
    "0=blood donor": CLASSES[0],
    "0s=suspect blood donor": CLASSES[1],
    "1=hepatitis": CLASSES[2],
    "2=fibrosis": CLASSES[3],
    "3=cirrhosis": CLASSES[4],
}


def prepare_patient(values):
    patient = {}
    for column in NUMERIC_FEATURES:
        value = values.get(column, "").strip()
        if not value:
            patient[column] = float("nan")
            continue
        try:
            number = float(value)
        except ValueError:
            raise ValueError(f"{column} must be a number or left blank.") from None
        if not pd.notna(number) or number in (float("inf"), float("-inf")) or number < 0:
            raise ValueError(f"{column} must be a finite, non-negative number.")
        patient[column] = number
    if pd.isna(patient["Age"]) or all(pd.isna(patient[column]) for column in NUMERIC_FEATURES[1:]):
        raise ValueError("Enter age and at least one laboratory measurement.")
    sex = values.get("Sex", "")
    if sex not in ("m", "f", ""):
        raise ValueError("Sex must be m, f, or missing.")
    patient["Sex"] = sex or float("nan")
    return pd.DataFrame([patient], columns=FEATURES)


def prepare_data(data):
    required = ["Category", *FEATURES]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    data = data[required].copy()
    labels = data["Category"].astype("string").str.strip().str.casefold()
    data["Category"] = labels.map(LABELS)
    if data["Category"].isna().any():
        raise ValueError("Category contains missing or unrecognized labels.")
    counts = data["Category"].value_counts().reindex(CLASSES, fill_value=0)
    if (counts < 2).any():
        raise ValueError("Each of the five categories must have at least two rows.")

    for column in NUMERIC_FEATURES:
        try:
            data[column] = pd.to_numeric(data[column], errors="raise")
        except (ValueError, TypeError):
            raise ValueError(f"{column} must contain numbers or missing values.") from None
        if data[column].isin([float("inf"), float("-inf")]).any() or (data[column] < 0).any():
            raise ValueError(f"{column} must contain finite, non-negative values.")

    data["Sex"] = data["Sex"].astype("string").str.strip().str.lower()
    data["Sex"] = data["Sex"].replace({"": pd.NA, "male": "m", "female": "f"})
    if not data["Sex"].dropna().isin(["m", "f"]).all():
        raise ValueError("Sex must be m, f, male, female, or missing.")
    data["Sex"] = data["Sex"].astype(object).where(data["Sex"].notna(), float("nan"))
    return data


def train_and_evaluate(data):
    data = prepare_data(data)
    train_parts, test_parts = [], []
    for category in CLASSES:
        rows = data[data["Category"] == category].sample(frac=1, random_state=42)
        test_size = max(1, int(len(rows) * 0.2))
        test_parts.append(rows.iloc[:test_size])
        train_parts.append(rows.iloc[test_size:])
    train = pd.concat(train_parts)
    test = pd.concat(test_parts)
    empty = [column for column in FEATURES if train[column].isna().all()]
    if empty:
        raise ValueError(f"Training split has no observed values for: {', '.join(empty)}")

    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        ("sex", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), ["Sex"]),
    ])
    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        )),
    ])
    model.fit(train[FEATURES], train["Category"])
    predicted = model.predict(test[FEATURES])
    return {
        "model": model,
        "counts": data["Category"].value_counts().reindex(CLASSES, fill_value=0),
        "train_size": len(train),
        "test_size": len(test),
        "accuracy": accuracy_score(test["Category"], predicted),
        "macro_f1": f1_score(test["Category"], predicted, labels=CLASSES, average="macro", zero_division=0),
        "report": pd.DataFrame(classification_report(
            test["Category"], predicted, labels=CLASSES, output_dict=True, zero_division=0
        )).transpose(),
        "confusion": pd.DataFrame(
            confusion_matrix(test["Category"], predicted, labels=CLASSES),
            index=CLASSES, columns=CLASSES,
        ),
    }
